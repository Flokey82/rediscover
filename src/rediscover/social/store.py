"""Separate SQLite Datastore (`data/social.db`) for Ancient Personal Communications & Signed Social Graphs.

Tables:
  - letters:           Primary historical letters/messages (sender, recipient, date, place, archive, text, translation)
  - letters_fts:       FTS5 full-text search across original text, English translation, summary & titles
  - actors:            Resolved people / social actors (canonical name, patronymic, role, archive, active dates, aliases)
  - actor_mentions:    Every letter-level mention of an actor (`sender`, `recipient`, `carrier`, `subject`, `mentioned`)
  - interactions:      Directed signed social edges (`A -> B` with kind, polarity -1..+1, topic, quote, letter_id)
  - opinions:          Triadic gossip / third-party opinion records (`speaker A -> audience B about target C`, polarity, topic, claim, quote)
  - drama_threads:     Reconstructed multi-letter disputes, negotiations, rumors, or family arcs
  - skeptic_audits:    Adversarial Prosopography Skeptic audits flagging suspicious actor merges / identity collisions
  - actor_curations:   Human-verified splits, merges, notes & reputation annotations
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import unicodedata
from pathlib import Path
from typing import Any


SOCIAL_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 15000;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS letters (
    letter_id TEXT PRIMARY KEY,
    archive TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'latin',
    title TEXT NOT NULL DEFAULT '',
    sender_raw TEXT NOT NULL DEFAULT '',
    recipient_raw TEXT NOT NULL DEFAULT '',
    origin_place TEXT NOT NULL DEFAULT '',
    dest_place TEXT NOT NULL DEFAULT '',
    date_ce INTEGER,
    date_display TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL DEFAULT '',
    english_text TEXT NOT NULL DEFAULT '',
    english_summary TEXT NOT NULL DEFAULT '',
    tone TEXT NOT NULL DEFAULT '',
    topics_json TEXT NOT NULL DEFAULT '[]',
    source_url TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    extracted INTEGER NOT NULL DEFAULT 0,
    model_used TEXT NOT NULL DEFAULT '',
    extracted_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_letters_archive_date ON letters(archive, date_ce);
CREATE INDEX IF NOT EXISTS idx_letters_extracted ON letters(archive, extracted);

CREATE VIRTUAL TABLE IF NOT EXISTS letters_fts USING fts5(
    letter_id UNINDEXED,
    title,
    sender_raw,
    recipient_raw,
    raw_text,
    english_text,
    english_summary
);

CREATE TABLE IF NOT EXISTS actors (
    actor_id INTEGER PRIMARY KEY AUTOINCREMENT,
    archive TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    norm_key TEXT NOT NULL,
    patronymic_or_role TEXT NOT NULL DEFAULT '',
    aliases_json TEXT NOT NULL DEFAULT '[]',
    places_json TEXT NOT NULL DEFAULT '[]',
    date_min_ce INTEGER,
    date_max_ce INTEGER,
    letter_count INTEGER NOT NULL DEFAULT 0,
    mention_count INTEGER NOT NULL DEFAULT 0,
    community_id INTEGER,
    reputation_score REAL NOT NULL DEFAULT 0.0,
    positive_mentions INTEGER NOT NULL DEFAULT 0,
    negative_mentions INTEGER NOT NULL DEFAULT 0,
    gossip_about_count INTEGER NOT NULL DEFAULT 0,
    bio_summary TEXT NOT NULL DEFAULT '',
    curator_note TEXT NOT NULL DEFAULT '',
    skeptic_flag TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(archive, norm_key)
);

CREATE INDEX IF NOT EXISTS idx_actors_archive_mentions ON actors(archive, mention_count DESC);

CREATE TABLE IF NOT EXISTS actor_mentions (
    mention_id INTEGER PRIMARY KEY AUTOINCREMENT,
    letter_id TEXT NOT NULL REFERENCES letters(letter_id) ON DELETE CASCADE,
    actor_id INTEGER NOT NULL REFERENCES actors(actor_id) ON DELETE CASCADE,
    surface_name TEXT NOT NULL DEFAULT '',
    role_in_letter TEXT NOT NULL DEFAULT 'mentioned',
    role_hint TEXT NOT NULL DEFAULT '',
    UNIQUE(letter_id, actor_id, role_in_letter)
);

CREATE INDEX IF NOT EXISTS idx_am_letter ON actor_mentions(letter_id);
CREATE INDEX IF NOT EXISTS idx_am_actor ON actor_mentions(actor_id);

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    letter_id TEXT NOT NULL REFERENCES letters(letter_id) ON DELETE CASCADE,
    archive TEXT NOT NULL,
    src_actor_id INTEGER NOT NULL REFERENCES actors(actor_id) ON DELETE CASCADE,
    dst_actor_id INTEGER NOT NULL REFERENCES actors(actor_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    sign TEXT NOT NULL DEFAULT 'neutral',
    polarity REAL NOT NULL DEFAULT 0.0,
    topic TEXT NOT NULL DEFAULT 'general',
    summary TEXT NOT NULL DEFAULT '',
    quote TEXT NOT NULL DEFAULT '',
    confidence TEXT NOT NULL DEFAULT 'medium',
    date_ce INTEGER,
    model_used TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_inter_archive ON interactions(archive, sign);
CREATE INDEX IF NOT EXISTS idx_inter_src ON interactions(src_actor_id);
CREATE INDEX IF NOT EXISTS idx_inter_dst ON interactions(dst_actor_id);
CREATE INDEX IF NOT EXISTS idx_inter_letter ON interactions(letter_id);

CREATE TABLE IF NOT EXISTS opinions (
    opinion_id INTEGER PRIMARY KEY AUTOINCREMENT,
    letter_id TEXT NOT NULL REFERENCES letters(letter_id) ON DELETE CASCADE,
    archive TEXT NOT NULL,
    speaker_actor_id INTEGER NOT NULL REFERENCES actors(actor_id) ON DELETE CASCADE,
    audience_actor_id INTEGER REFERENCES actors(actor_id) ON DELETE SET NULL,
    target_actor_id INTEGER NOT NULL REFERENCES actors(actor_id) ON DELETE CASCADE,
    polarity REAL NOT NULL DEFAULT 0.0,
    stance TEXT NOT NULL DEFAULT 'neutral',
    topic TEXT NOT NULL DEFAULT 'gossip',
    claim TEXT NOT NULL DEFAULT '',
    quote TEXT NOT NULL DEFAULT '',
    is_gossip INTEGER NOT NULL DEFAULT 1,
    confidence TEXT NOT NULL DEFAULT 'medium',
    date_ce INTEGER,
    model_used TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_op_archive ON opinions(archive, stance);
CREATE INDEX IF NOT EXISTS idx_op_target ON opinions(target_actor_id);
CREATE INDEX IF NOT EXISTS idx_op_speaker ON opinions(speaker_actor_id);
CREATE INDEX IF NOT EXISTS idx_op_letter ON opinions(letter_id);

CREATE TABLE IF NOT EXISTS skeptic_audits (
    actor_id INTEGER PRIMARY KEY REFERENCES actors(actor_id) ON DELETE CASCADE,
    verdict TEXT NOT NULL DEFAULT 'coherent',
    risk_score REAL NOT NULL DEFAULT 0.0,
    summary TEXT NOT NULL DEFAULT '',
    suspected_identities_json TEXT NOT NULL DEFAULT '[]',
    model_used TEXT NOT NULL DEFAULT '',
    audited_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS doppelganger_audits (
    actor_a_id INTEGER NOT NULL REFERENCES actors(actor_id) ON DELETE CASCADE,
    actor_b_id INTEGER NOT NULL REFERENCES actors(actor_id) ON DELETE CASCADE,
    verdict TEXT NOT NULL DEFAULT 'uncertain',
    confidence REAL NOT NULL DEFAULT 0.0,
    recommended_keep_id INTEGER,
    recommended_name TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    evidence_for_json TEXT NOT NULL DEFAULT '[]',
    evidence_against_json TEXT NOT NULL DEFAULT '[]',
    dismissed INTEGER NOT NULL DEFAULT 0,
    model_used TEXT NOT NULL DEFAULT '',
    audited_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (actor_a_id, actor_b_id),
    CHECK (actor_a_id < actor_b_id)
);
"""


def build_date_filter_sql(
    col: str,
    date_from: int | None = None,
    date_to: int | None = None,
    include_undated: bool = False,
) -> tuple[str | None, list[Any]]:
    """Build a parameterized SQL predicate for `[date_from, date_to]` CE filtering."""
    if date_from is None and date_to is None:
        return None, []
    lo, hi = date_from, date_to
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    parts: list[str] = []
    params: list[Any] = []
    if lo is not None:
        parts.append(f"{col} >= ?")
        params.append(int(lo))
    if hi is not None:
        parts.append(f"{col} <= ?")
        params.append(int(hi))
    inner = " AND ".join(parts)
    if include_undated:
        return f"({col} IS NULL OR ({inner}))", params
    return f"({col} IS NOT NULL AND {inner})", params


def normalize_actor_key(name: str, patronymic_or_role: str = "", bucket_century: int | None = None) -> str:
    """Normalize a personal name into a conservative collision-resistant key."""
    s = unicodedata.normalize("NFKD", (name or "").strip().lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9\u0370-\u03ff\u0590-\u05ff\u0600-\u06ff]+", "_", s).strip("_")
    if not s:
        return "unknown"
    # Keep distinct time buckets (+/- 80y blocks) so two people 200 years apart never auto-merge!
    if bucket_century is not None:
        return f"{s}__c{bucket_century}"
    return s


class SocialStore:
    """Thread-safe SQLite store for `data/social.db`."""

    def __init__(self, db_path: Path | str = Path("data/social.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SOCIAL_SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------ letters
    def upsert_letter(self, rec: dict[str, Any]) -> None:
        lid = str(rec["letter_id"]).strip()
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT INTO letters (
                    letter_id, archive, language, title, sender_raw, recipient_raw,
                    origin_place, dest_place, date_ce, date_display,
                    raw_text, english_text, english_summary, tone, topics_json,
                    source_url, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(letter_id) DO UPDATE SET
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE letters.title END,
                    sender_raw = CASE WHEN excluded.sender_raw != '' THEN excluded.sender_raw ELSE letters.sender_raw END,
                    recipient_raw = CASE WHEN excluded.recipient_raw != '' THEN excluded.recipient_raw ELSE letters.recipient_raw END,
                    origin_place = CASE WHEN excluded.origin_place != '' THEN excluded.origin_place ELSE letters.origin_place END,
                    dest_place = CASE WHEN excluded.dest_place != '' THEN excluded.dest_place ELSE letters.dest_place END,
                    date_ce = COALESCE(excluded.date_ce, letters.date_ce),
                    date_display = CASE WHEN excluded.date_display != '' THEN excluded.date_display ELSE letters.date_display END,
                    raw_text = CASE WHEN excluded.raw_text != '' THEN excluded.raw_text ELSE letters.raw_text END,
                    english_text = CASE WHEN excluded.english_text != '' THEN excluded.english_text ELSE letters.english_text END,
                    source_url = CASE WHEN excluded.source_url != '' THEN excluded.source_url ELSE letters.source_url END,
                    metadata_json = CASE WHEN excluded.metadata_json != '{}' THEN excluded.metadata_json ELSE letters.metadata_json END
                """,
                (
                    lid,
                    str(rec.get("archive") or "custom"),
                    str(rec.get("language") or "latin"),
                    str(rec.get("title") or lid),
                    str(rec.get("sender_raw") or ""),
                    str(rec.get("recipient_raw") or ""),
                    str(rec.get("origin_place") or ""),
                    str(rec.get("dest_place") or ""),
                    rec.get("date_ce"),
                    str(rec.get("date_display") or ""),
                    str(rec.get("raw_text") or ""),
                    str(rec.get("english_text") or ""),
                    str(rec.get("english_summary") or ""),
                    str(rec.get("tone") or ""),
                    json.dumps(rec.get("topics") or [], ensure_ascii=False),
                    str(rec.get("source_url") or ""),
                    json.dumps(rec.get("metadata") or {}, ensure_ascii=False),
                ),
            )
            self._sync_letter_fts(lid)

    def _sync_letter_fts(self, letter_id: str) -> None:
        row = self.conn.execute(
            "SELECT letter_id, title, sender_raw, recipient_raw, raw_text, english_text, english_summary FROM letters WHERE letter_id = ?",
            (letter_id,),
        ).fetchone()
        if not row:
            return
        self.conn.execute("DELETE FROM letters_fts WHERE letter_id = ?", (letter_id,))
        self.conn.execute(
            "INSERT INTO letters_fts (letter_id, title, sender_raw, recipient_raw, raw_text, english_text, english_summary) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                row["letter_id"],
                row["title"],
                row["sender_raw"],
                row["recipient_raw"],
                row["raw_text"],
                row["english_text"],
                row["english_summary"],
            ),
        )

    def list_archives(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT archive,
                       COUNT(*) AS letter_count,
                       SUM(CASE WHEN extracted = 1 THEN 1 ELSE 0 END) AS extracted_count,
                       MIN(date_ce) AS min_ce,
                       MAX(date_ce) AS max_ce
                FROM letters
                GROUP BY archive
                ORDER BY letter_count DESC
                """
            ).fetchall()
            out = []
            for r in rows:
                arch = str(r["archive"])
                a_cnt = int(self.conn.execute("SELECT COUNT(*) FROM actors WHERE archive = ?", (arch,)).fetchone()[0])
                i_cnt = int(self.conn.execute("SELECT COUNT(*) FROM interactions WHERE archive = ?", (arch,)).fetchone()[0])
                o_cnt = int(self.conn.execute("SELECT COUNT(*) FROM opinions WHERE archive = ?", (arch,)).fetchone()[0])
                out.append(
                    {
                        "archive": arch,
                        "letter_count": int(r["letter_count"]),
                        "extracted_count": int(r["extracted_count"] or 0),
                        "actor_count": a_cnt,
                        "interaction_count": i_cnt,
                        "opinion_count": o_cnt,
                        "min_ce": r["min_ce"],
                        "max_ce": r["max_ce"],
                    }
                )
            return out

    def stats(self, archive: str | None = None) -> dict[str, Any]:
        with self._lock:
            w = "WHERE archive = ?" if archive else ""
            p = (archive,) if archive else ()
            l_tot, l_ext = self.conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM(CASE WHEN extracted=1 THEN 1 ELSE 0 END), 0) FROM letters {w}", p
            ).fetchone()
            a_cnt = self.conn.execute(f"SELECT COUNT(*) FROM actors {w}", p).fetchone()[0]
            i_cnt = self.conn.execute(f"SELECT COUNT(*) FROM interactions {w}", p).fetchone()[0]
            o_cnt = self.conn.execute(f"SELECT COUNT(*) FROM opinions {w}", p).fetchone()[0]
            g_cnt = self.conn.execute(
                f"SELECT COUNT(*) FROM opinions {'WHERE archive = ? AND is_gossip = 1' if archive else 'WHERE is_gossip = 1'}",
                p,
            ).fetchone()[0]
            return {
                "archive": archive or "all",
                "letters": int(l_tot),
                "extracted_letters": int(l_ext),
                "actors": int(a_cnt),
                "interactions": int(i_cnt),
                "opinions": int(o_cnt),
                "gossip_count": int(g_cnt),
                "archives": self.list_archives(),
            }

    def get_timeline_histogram(
        self,
        archive: str | None = None,
        bins: int = 68,
        extracted: str = "",
        has_translation: str = "",
        q: str = "",
        date_from: int | None = None,
        date_to: int | None = None,
    ) -> dict[str, Any]:
        """Compute a date-binned histogram of letters (total & extracted) for the timeline chart & navigator.

        When `date_from`/`date_to` are supplied, automatically re-bins at higher temporal resolution
        across that zoomed window (e.g. down to 1-year bars).
        """
        with self._lock:
            where = ["1=1"]
            params: list[Any] = []
            if archive and archive != "all":
                where.append("l.archive = ?")
                params.append(archive)
            if extracted == "yes":
                where.append("l.extracted = 1")
            elif extracted == "no":
                where.append("l.extracted = 0")
            if has_translation == "yes":
                where.append("LENGTH(COALESCE(l.english_text, '')) > 20")
            elif has_translation == "no":
                where.append("LENGTH(COALESCE(l.english_text, '')) <= 20")
            ql = q.strip()
            if ql:
                like = f"%{ql}%"
                where.append(
                    "(l.title LIKE ? OR l.sender_raw LIKE ? OR l.recipient_raw LIKE ? "
                    "OR l.raw_text LIKE ? OR l.english_text LIKE ? OR l.english_summary LIKE ?)"
                )
                params.extend([like, like, like, like, like, like])

            rows = self.conn.execute(
                f"SELECT l.date_ce, l.extracted FROM letters l WHERE {' AND '.join(where)}",
                params,
            ).fetchall()

        zoom_lo, zoom_hi = date_from, date_to
        if zoom_lo is not None and zoom_hi is not None and zoom_lo > zoom_hi:
            zoom_lo, zoom_hi = zoom_hi, zoom_lo
        has_zoom = zoom_lo is not None or zoom_hi is not None

        dated: list[tuple[int, int]] = []
        undated_total = 0
        undated_extracted = 0
        for r in rows:
            d = r["date_ce"]
            ex = 1 if int(r["extracted"] or 0) == 1 else 0
            if d is None:
                undated_total += 1
                undated_extracted += ex
            else:
                di = int(d)
                if zoom_lo is not None and di < zoom_lo:
                    continue
                if zoom_hi is not None and di > zoom_hi:
                    continue
                dated.append((di, ex))

        if not dated and not has_zoom:
            return {
                "archive": archive or "all",
                "min_ce": None,
                "max_ce": None,
                "axis_min": None,
                "axis_max": None,
                "bin_width": 1,
                "dated_count": 0,
                "undated_count": undated_total,
                "extracted_dated_count": 0,
                "extracted_undated_count": undated_extracted,
                "max_bin_total": 0,
                "bins": [],
            }

        min_ce = min((d for d, _ in dated), default=None)
        max_ce = max((d for d, _ in dated), default=None)
        extracted_dated = sum(ex for _, ex in dated)

        bound_lo = zoom_lo if zoom_lo is not None else min_ce
        bound_hi = zoom_hi if zoom_hi is not None else max_ce
        if bound_lo is None or bound_hi is None:
            return {
                "archive": archive or "all",
                "min_ce": min_ce,
                "max_ce": max_ce,
                "axis_min": bound_lo,
                "axis_max": bound_hi,
                "bin_width": 1,
                "dated_count": len(dated),
                "undated_count": undated_total,
                "extracted_dated_count": extracted_dated,
                "extracted_undated_count": undated_extracted,
                "max_bin_total": 0,
                "bins": [],
            }
        if bound_lo > bound_hi:
            bound_lo, bound_hi = bound_hi, bound_lo

        span = bound_hi - bound_lo
        target_bins = max(12, min(120, int(bins)))

        if span == 0:
            bin_width = 1
            axis_min = bound_lo
            axis_max = bound_hi
            bin_list = [
                {
                    "start_ce": bound_lo,
                    "end_ce": bound_hi,
                    "total": len(dated),
                    "extracted": extracted_dated,
                }
            ]
        else:
            nice_steps = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000]
            bin_width = nice_steps[-1]
            for step in nice_steps:
                a_min = (bound_lo // step) * step
                a_max = (bound_hi // step) * step + step - 1
                if (a_max - a_min + 1) // step <= target_bins:
                    bin_width = step
                    break
            else:
                bin_width = max(1, ((span + 1) + target_bins - 1) // target_bins)

            axis_min = (bound_lo // bin_width) * bin_width
            axis_max = (bound_hi // bin_width) * bin_width + bin_width - 1
            n_bins = max(1, (axis_max - axis_min + 1) // bin_width)
            totals = [0] * n_bins
            exts = [0] * n_bins
            for d, ex in dated:
                idx = min(n_bins - 1, max(0, (d - axis_min) // bin_width))
                totals[idx] += 1
                exts[idx] += ex

            bin_list = [
                {
                    "start_ce": axis_min + i * bin_width,
                    "end_ce": axis_min + (i + 1) * bin_width - 1,
                    "total": totals[i],
                    "extracted": exts[i],
                }
                for i in range(n_bins)
            ]

        return {
            "archive": archive or "all",
            "min_ce": min_ce,
            "max_ce": max_ce,
            "axis_min": axis_min,
            "axis_max": axis_max,
            "bin_width": bin_width,
            "dated_count": len(dated),
            "undated_count": undated_total,
            "extracted_dated_count": extracted_dated,
            "extracted_undated_count": undated_extracted,
            "max_bin_total": max((b["total"] for b in bin_list), default=0),
            "bins": bin_list,
        }

    def list_letters(
        self,
        archive: str | None = None,
        extracted: str = "",
        has_translation: str = "",
        q: str = "",
        date_from: int | None = None,
        date_to: int | None = None,
        include_undated: bool = False,
        limit: int = 80,
        offset: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            where = ["1=1"]
            params: list[Any] = []
            if archive and archive != "all":
                where.append("l.archive = ?")
                params.append(archive)
            if extracted == "yes":
                where.append("l.extracted = 1")
            elif extracted == "no":
                where.append("l.extracted = 0")
            if has_translation == "yes":
                where.append("LENGTH(COALESCE(l.english_text, '')) > 20")
            elif has_translation == "no":
                where.append("LENGTH(COALESCE(l.english_text, '')) <= 20")
            date_sql, date_params = build_date_filter_sql("l.date_ce", date_from, date_to, include_undated)
            if date_sql:
                where.append(date_sql)
                params.extend(date_params)
            ql = q.strip()
            if ql:
                like = f"%{ql}%"
                where.append(
                    "(l.title LIKE ? OR l.sender_raw LIKE ? OR l.recipient_raw LIKE ? "
                    "OR l.raw_text LIKE ? OR l.english_text LIKE ? OR l.english_summary LIKE ?)"
                )
                params.extend([like, like, like, like, like, like])

            total = int(
                self.conn.execute(f"SELECT COUNT(*) FROM letters l WHERE {' AND '.join(where)}", params).fetchone()[0]
            )
            rows = self.conn.execute(
                f"""
                SELECT l.*,
                       (LENGTH(COALESCE(l.english_text, '')) > 20) AS has_english_translation,
                       (SELECT COUNT(*) FROM opinions o WHERE o.letter_id = l.letter_id) AS opinion_count,
                       (SELECT COUNT(*) FROM interactions i WHERE i.letter_id = l.letter_id) AS interaction_count
                FROM letters l
                WHERE {' AND '.join(where)}
                ORDER BY l.extracted DESC, (LENGTH(COALESCE(l.english_text, '')) > 20) DESC, l.date_ce IS NULL, l.date_ce ASC, l.letter_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
            items = []
            for r in rows:
                d = dict(r)
                d["extracted"] = bool(d.get("extracted"))
                d["has_english_translation"] = bool(d.get("has_english_translation"))
                try:
                    d["topics"] = json.loads(d.pop("topics_json", "[]"))
                except Exception:
                    d["topics"] = []
                try:
                    d["metadata"] = json.loads(d.pop("metadata_json", "{}"))
                except Exception:
                    d["metadata"] = {}
                items.append(d)
            return {"total": total, "items": items}

    def get_letter_detail(self, letter_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self.conn.execute("SELECT * FROM letters WHERE letter_id = ?", (letter_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["extracted"] = bool(d.get("extracted"))
            d["topics"] = json.loads(d.pop("topics_json", "[]") or "[]")
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
            d["mentions"] = [
                dict(m)
                for m in self.conn.execute(
                    """
                    SELECT am.*, a.canonical_name, a.patronymic_or_role, a.reputation_score
                    FROM actor_mentions am
                    JOIN actors a ON a.actor_id = am.actor_id
                    WHERE am.letter_id = ?
                    ORDER BY am.role_in_letter
                    """,
                    (letter_id,),
                ).fetchall()
            ]
            d["interactions"] = [
                dict(x)
                for x in self.conn.execute(
                    """
                    SELECT i.*, s.canonical_name AS src_name, t.canonical_name AS dst_name
                    FROM interactions i
                    JOIN actors s ON s.actor_id = i.src_actor_id
                    JOIN actors t ON t.actor_id = i.dst_actor_id
                    WHERE i.letter_id = ?
                    ORDER BY i.interaction_id ASC
                    """,
                    (letter_id,),
                ).fetchall()
            ]
            d["opinions"] = [
                dict(x)
                for x in self.conn.execute(
                    """
                    SELECT o.*, sp.canonical_name AS speaker_name,
                           au.canonical_name AS audience_name,
                           tg.canonical_name AS target_name
                    FROM opinions o
                    JOIN actors sp ON sp.actor_id = o.speaker_actor_id
                    LEFT JOIN actors au ON au.actor_id = o.audience_actor_id
                    JOIN actors tg ON tg.actor_id = o.target_actor_id
                    WHERE o.letter_id = ?
                    ORDER BY o.opinion_id ASC
                    """,
                    (letter_id,),
                ).fetchall()
            ]
            return d

    # ------------------------------------------------------------------ actors & resolution
    def upsert_actor(
        self,
        *,
        archive: str,
        name: str,
        patronymic_or_role: str = "",
        place: str = "",
        date_ce: int | None = None,
    ) -> int:
        clean_name = (name or "").strip()
        if not clean_name:
            clean_name = "Unknown"
        bucket = (int(date_ce) // 80) if date_ce is not None else None
        norm_key = normalize_actor_key(clean_name, patronymic_or_role, bucket_century=bucket)

        with self._lock, self.conn:
            # First check exact archive + norm_key; if undated, try matching existing dated actor with same base name
            row = self.conn.execute(
                "SELECT * FROM actors WHERE archive = ? AND norm_key = ?", (archive, norm_key)
            ).fetchone()
            if row is None and bucket is None:
                base = normalize_actor_key(clean_name)
                row = self.conn.execute(
                    "SELECT * FROM actors WHERE archive = ? AND (norm_key = ? OR norm_key LIKE ?) ORDER BY mention_count DESC LIMIT 1",
                    (archive, base, f"{base}__c%"),
                ).fetchone()
            if row is not None:
                aid = int(row["actor_id"])
                aliases = json.loads(row["aliases_json"] or "[]")
                if clean_name not in aliases and clean_name != row["canonical_name"]:
                    aliases.append(clean_name)
                places = json.loads(row["places_json"] or "[]")
                if place and place not in places:
                    places.append(place)
                dmin = row["date_min_ce"]
                dmax = row["date_max_ce"]
                if date_ce is not None:
                    dmin = min(dmin, date_ce) if dmin is not None else date_ce
                    dmax = max(dmax, date_ce) if dmax is not None else date_ce
                prole = row["patronymic_or_role"] or patronymic_or_role
                self.conn.execute(
                    """
                    UPDATE actors
                    SET aliases_json = ?, places_json = ?, patronymic_or_role = ?,
                        date_min_ce = ?, date_max_ce = ?, updated_at = datetime('now')
                    WHERE actor_id = ?
                    """,
                    (json.dumps(aliases[:12], ensure_ascii=False), json.dumps(places[:10], ensure_ascii=False), prole, dmin, dmax, aid),
                )
                return aid

            cur = self.conn.execute(
                """
                INSERT INTO actors (
                    archive, canonical_name, norm_key, patronymic_or_role,
                    aliases_json, places_json, date_min_ce, date_max_ce
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    archive,
                    clean_name,
                    norm_key,
                    patronymic_or_role.strip(),
                    json.dumps([], ensure_ascii=False),
                    json.dumps([place] if place else [], ensure_ascii=False),
                    date_ce,
                    date_ce,
                ),
            )
            return int(cur.lastrowid)

    def refresh_actor_metrics(self, archive: str | None = None) -> None:
        """Recompute mention counts, letter counts, reputation scores & gossip counts for actors."""
        with self._lock, self.conn:
            w = "WHERE archive = ?" if archive else ""
            p = (archive,) if archive else ()
            aids = [int(r[0]) for r in self.conn.execute(f"SELECT actor_id FROM actors {w}", p).fetchall()]
            for aid in aids:
                lcnt, mcnt = self.conn.execute(
                    "SELECT COUNT(DISTINCT letter_id), COUNT(*) FROM actor_mentions WHERE actor_id = ?", (aid,)
                ).fetchone()
                op_rows = self.conn.execute(
                    "SELECT polarity, is_gossip FROM opinions WHERE target_actor_id = ?", (aid,)
                ).fetchall()
                in_rows = self.conn.execute(
                    "SELECT polarity FROM interactions WHERE dst_actor_id = ?", (aid,)
                ).fetchall()
                pols = [float(r["polarity"]) for r in op_rows] + [float(r["polarity"]) * 0.6 for r in in_rows]
                pos = sum(1 for r in op_rows if float(r["polarity"]) > 0.15) + sum(1 for r in in_rows if float(r["polarity"]) > 0.15)
                neg = sum(1 for r in op_rows if float(r["polarity"]) < -0.15) + sum(1 for r in in_rows if float(r["polarity"]) < -0.15)
                gos = sum(1 for r in op_rows if int(r["is_gossip"]))
                rep = round(sum(pols) / len(pols), 3) if pols else 0.0
                self.conn.execute(
                    """
                    UPDATE actors
                    SET letter_count = ?, mention_count = ?, reputation_score = ?,
                        positive_mentions = ?, negative_mentions = ?, gossip_about_count = ?,
                        updated_at = datetime('now')
                    WHERE actor_id = ?
                    """,
                    (int(lcnt), int(mcnt), rep, int(pos), int(neg), int(gos), aid),
                )

    def list_actors(
        self,
        archive: str | None = None,
        q: str = "",
        sort: str = "mentions",
        limit: int = 120,
    ) -> list[dict[str, Any]]:
        with self._lock:
            where = ["a.mention_count > 0"]
            params: list[Any] = []
            if archive and archive != "all":
                where.append("a.archive = ?")
                params.append(archive)
            if q.strip():
                like = f"%{q.strip()}%"
                where.append("(a.canonical_name LIKE ? OR a.aliases_json LIKE ? OR a.patronymic_or_role LIKE ? OR a.places_json LIKE ?)")
                params.extend([like, like, like, like])
            order_map = {
                "mentions": "a.mention_count DESC, a.letter_count DESC",
                "gossip": "a.gossip_about_count DESC, a.negative_mentions DESC",
                "worst_rep": "a.reputation_score ASC, a.negative_mentions DESC",
                "best_rep": "a.reputation_score DESC, a.positive_mentions DESC",
            }
            order_sql = order_map.get(sort, order_map["mentions"])
            rows = self.conn.execute(
                f"""
                SELECT a.*, sa.verdict AS skeptic_verdict, sa.risk_score AS skeptic_risk, sa.summary AS skeptic_summary
                FROM actors a
                LEFT JOIN skeptic_audits sa ON sa.actor_id = a.actor_id
                WHERE {' AND '.join(where)}
                ORDER BY {order_sql}
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["aliases"] = json.loads(d.pop("aliases_json", "[]") or "[]")
                d["places"] = json.loads(d.pop("places_json", "[]") or "[]")
                out.append(d)
            return out

    def get_actor_detail(self, actor_id: int) -> dict[str, Any] | None:
        with self._lock:
            r = self.conn.execute(
                """
                SELECT a.*, sa.verdict AS skeptic_verdict, sa.risk_score AS skeptic_risk,
                       sa.summary AS skeptic_summary, sa.suspected_identities_json, sa.model_used AS skeptic_model
                FROM actors a
                LEFT JOIN skeptic_audits sa ON sa.actor_id = a.actor_id
                WHERE a.actor_id = ?
                """,
                (actor_id,),
            ).fetchone()
            if not r:
                return None
            d = dict(r)
            d["aliases"] = json.loads(d.pop("aliases_json", "[]") or "[]")
            d["places"] = json.loads(d.pop("places_json", "[]") or "[]")
            d["suspected_identities"] = json.loads(d.pop("suspected_identities_json", "[]") or "[]")
            d["letters"] = [
                dict(x)
                for x in self.conn.execute(
                    """
                    SELECT l.letter_id, l.archive, l.title, l.date_ce, l.date_display,
                           l.sender_raw, l.recipient_raw, l.english_summary, l.tone,
                           am.role_in_letter, am.surface_name
                    FROM actor_mentions am
                    JOIN letters l ON l.letter_id = am.letter_id
                    WHERE am.actor_id = ?
                    ORDER BY l.date_ce IS NULL, l.date_ce ASC
                    """,
                    (actor_id,),
                ).fetchall()
            ]
            d["opinions_about"] = [
                dict(x)
                for x in self.conn.execute(
                    """
                    SELECT o.*, sp.canonical_name AS speaker_name, au.canonical_name AS audience_name,
                           l.title AS letter_title, l.date_display
                    FROM opinions o
                    JOIN actors sp ON sp.actor_id = o.speaker_actor_id
                    LEFT JOIN actors au ON au.actor_id = o.audience_actor_id
                    JOIN letters l ON l.letter_id = o.letter_id
                    WHERE o.target_actor_id = ?
                    ORDER BY o.date_ce IS NULL, o.date_ce ASC
                    """,
                    (actor_id,),
                ).fetchall()
            ]
            d["opinions_spoken"] = [
                dict(x)
                for x in self.conn.execute(
                    """
                    SELECT o.*, tg.canonical_name AS target_name, au.canonical_name AS audience_name,
                           l.title AS letter_title, l.date_display
                    FROM opinions o
                    JOIN actors tg ON tg.actor_id = o.target_actor_id
                    LEFT JOIN actors au ON au.actor_id = o.audience_actor_id
                    JOIN letters l ON l.letter_id = o.letter_id
                    WHERE o.speaker_actor_id = ?
                    ORDER BY o.date_ce IS NULL, o.date_ce ASC
                    """,
                    (actor_id,),
                ).fetchall()
            ]
            d["interactions"] = [
                dict(x)
                for x in self.conn.execute(
                    """
                    SELECT i.*, s.canonical_name AS src_name, t.canonical_name AS dst_name,
                           l.title AS letter_title, l.date_display
                    FROM interactions i
                    JOIN actors s ON s.actor_id = i.src_actor_id
                    JOIN actors t ON t.actor_id = i.dst_actor_id
                    JOIN letters l ON l.letter_id = i.letter_id
                    WHERE i.src_actor_id = ? OR i.dst_actor_id = ?
                    ORDER BY i.date_ce IS NULL, i.date_ce ASC
                    """,
                    (actor_id, actor_id),
                ).fetchall()
            ]
            return d

    def list_opinions(
        self,
        archive: str | None = None,
        stance: str = "",
        topic: str = "",
        gossip_only: bool = False,
        q: str = "",
        limit: int = 120,
    ) -> list[dict[str, Any]]:
        with self._lock:
            where = ["1=1"]
            params: list[Any] = []
            if archive and archive != "all":
                where.append("o.archive = ?")
                params.append(archive)
            if stance:
                where.append("o.stance = ?")
                params.append(stance)
            if topic:
                where.append("o.topic = ?")
                params.append(topic)
            if gossip_only:
                where.append("o.is_gossip = 1")
            if q.strip():
                like = f"%{q.strip()}%"
                where.append(
                    "(o.claim LIKE ? OR o.quote LIKE ? OR sp.canonical_name LIKE ? "
                    "OR tg.canonical_name LIKE ? OR COALESCE(au.canonical_name, '') LIKE ?)"
                )
                params.extend([like, like, like, like, like])
            rows = self.conn.execute(
                f"""
                SELECT o.*,
                       sp.canonical_name AS speaker_name,
                       au.canonical_name AS audience_name,
                       tg.canonical_name AS target_name,
                       l.title AS letter_title,
                       l.date_display
                FROM opinions o
                JOIN actors sp ON sp.actor_id = o.speaker_actor_id
                LEFT JOIN actors au ON au.actor_id = o.audience_actor_id
                JOIN actors tg ON tg.actor_id = o.target_actor_id
                JOIN letters l ON l.letter_id = o.letter_id
                WHERE {' AND '.join(where)}
                ORDER BY ABS(o.polarity) DESC, o.opinion_id DESC
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["is_gossip"] = bool(d.get("is_gossip"))
                out.append(d)
            return out

    def merge_actors(self, keep_actor_id: int, merge_actor_id: int) -> dict[str, Any]:
        """Curator action: merge `merge_actor_id` into `keep_actor_id` and recompute metrics."""
        if keep_actor_id == merge_actor_id:
            raise ValueError("Cannot merge an actor into itself")
        with self._lock, self.conn:
            keep = self.conn.execute("SELECT * FROM actors WHERE actor_id = ?", (keep_actor_id,)).fetchone()
            drop = self.conn.execute("SELECT * FROM actors WHERE actor_id = ?", (merge_actor_id,)).fetchone()
            if not keep or not drop:
                raise ValueError("Actor not found")
            aliases = json.loads(keep["aliases_json"] or "[]")
            for a in [drop["canonical_name"], *json.loads(drop["aliases_json"] or "[]")]:
                if a and a != keep["canonical_name"] and a not in aliases:
                    aliases.append(a)
            places = list(dict.fromkeys([*json.loads(keep["places_json"] or "[]"), *json.loads(drop["places_json"] or "[]")]))
            # Re-point mentions, interactions, opinions cleanly
            for m in self.conn.execute("SELECT letter_id, surface_name, role_in_letter, role_hint FROM actor_mentions WHERE actor_id = ?", (merge_actor_id,)).fetchall():
                self.conn.execute(
                    "INSERT OR IGNORE INTO actor_mentions (letter_id, actor_id, surface_name, role_in_letter, role_hint) VALUES (?, ?, ?, ?, ?)",
                    (m["letter_id"], keep_actor_id, m["surface_name"], m["role_in_letter"], m["role_hint"]),
                )
            self.conn.execute("DELETE FROM actor_mentions WHERE actor_id = ?", (merge_actor_id,))
            self.conn.execute("UPDATE interactions SET src_actor_id = ? WHERE src_actor_id = ?", (keep_actor_id, merge_actor_id))
            self.conn.execute("UPDATE interactions SET dst_actor_id = ? WHERE dst_actor_id = ?", (keep_actor_id, merge_actor_id))
            self.conn.execute("DELETE FROM interactions WHERE src_actor_id = dst_actor_id")
            self.conn.execute("UPDATE opinions SET speaker_actor_id = ? WHERE speaker_actor_id = ?", (keep_actor_id, merge_actor_id))
            self.conn.execute("UPDATE opinions SET audience_actor_id = ? WHERE audience_actor_id = ?", (keep_actor_id, merge_actor_id))
            self.conn.execute("UPDATE opinions SET target_actor_id = ? WHERE target_actor_id = ?", (keep_actor_id, merge_actor_id))
            self.conn.execute(
                "UPDATE actors SET aliases_json = ?, places_json = ? WHERE actor_id = ?",
                (json.dumps(aliases[:15], ensure_ascii=False), json.dumps(places[:12], ensure_ascii=False), keep_actor_id),
            )
            self.conn.execute("DELETE FROM actors WHERE actor_id = ?", (merge_actor_id,))
        self.refresh_actor_metrics(str(keep["archive"]))
        return self.get_actor_detail(keep_actor_id) or {}

    def save_actor_note(self, actor_id: int, note: str) -> dict[str, Any]:
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE actors SET curator_note = ?, updated_at = datetime('now') WHERE actor_id = ?",
                (note.strip(), actor_id),
            )
        return self.get_actor_detail(actor_id) or {}

    def save_skeptic_audit(self, actor_id: int, audit: dict[str, Any]) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT INTO skeptic_audits (actor_id, verdict, risk_score, summary, suspected_identities_json, model_used, audited_at)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(actor_id) DO UPDATE SET
                    verdict = excluded.verdict,
                    risk_score = excluded.risk_score,
                    summary = excluded.summary,
                    suspected_identities_json = excluded.suspected_identities_json,
                    model_used = excluded.model_used,
                    audited_at = datetime('now')
                """,
                (
                    actor_id,
                    str(audit.get("verdict") or "coherent"),
                    float(audit.get("risk_score") or 0.0),
                    str(audit.get("summary") or ""),
                    json.dumps(audit.get("suspected_identities") or [], ensure_ascii=False),
                    str(audit.get("model_used") or ""),
                ),
            )
            self.conn.execute(
                "UPDATE actors SET skeptic_flag = ? WHERE actor_id = ?",
                ("" if audit.get("verdict") == "coherent" else str(audit.get("verdict")), actor_id),
            )

    def save_doppelganger_audit(self, actor_a_id: int, actor_b_id: int, audit: dict[str, Any]) -> dict[str, Any]:
        a_id, b_id = (int(actor_a_id), int(actor_b_id))
        if a_id == b_id:
            raise ValueError("Cannot audit an actor against itself")
        if a_id > b_id:
            a_id, b_id = b_id, a_id
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT INTO doppelganger_audits (
                    actor_a_id, actor_b_id, verdict, confidence,
                    recommended_keep_id, recommended_name, summary,
                    evidence_for_json, evidence_against_json, dismissed, model_used, audited_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(actor_a_id, actor_b_id) DO UPDATE SET
                    verdict = excluded.verdict,
                    confidence = excluded.confidence,
                    recommended_keep_id = excluded.recommended_keep_id,
                    recommended_name = excluded.recommended_name,
                    summary = excluded.summary,
                    evidence_for_json = excluded.evidence_for_json,
                    evidence_against_json = excluded.evidence_against_json,
                    dismissed = excluded.dismissed,
                    model_used = excluded.model_used,
                    audited_at = datetime('now')
                """,
                (
                    a_id,
                    b_id,
                    str(audit.get("verdict") or "uncertain"),
                    float(audit.get("confidence") or 0.0),
                    int(audit["recommended_keep_id"]) if audit.get("recommended_keep_id") is not None else None,
                    str(audit.get("recommended_name") or ""),
                    str(audit.get("summary") or ""),
                    json.dumps(audit.get("evidence_for") or [], ensure_ascii=False),
                    json.dumps(audit.get("evidence_against") or [], ensure_ascii=False),
                    1 if audit.get("dismissed") else 0,
                    str(audit.get("model_used") or ""),
                ),
            )
        return self.get_doppelganger_audit(a_id, b_id) or {}

    def dismiss_doppelganger_pair(self, actor_a_id: int, actor_b_id: int, dismissed: bool = True) -> dict[str, Any]:
        a_id, b_id = (int(actor_a_id), int(actor_b_id))
        if a_id == b_id:
            raise ValueError("Cannot dismiss an actor against itself")
        if a_id > b_id:
            a_id, b_id = b_id, a_id
        with self._lock, self.conn:
            existing = self.conn.execute(
                "SELECT * FROM doppelganger_audits WHERE actor_a_id = ? AND actor_b_id = ?",
                (a_id, b_id),
            ).fetchone()
            if existing:
                self.conn.execute(
                    "UPDATE doppelganger_audits SET dismissed = ?, audited_at = datetime('now') WHERE actor_a_id = ? AND actor_b_id = ?",
                    (1 if dismissed else 0, a_id, b_id),
                )
            else:
                self.conn.execute(
                    """
                    INSERT INTO doppelganger_audits (actor_a_id, actor_b_id, verdict, confidence, summary, dismissed)
                    VALUES (?, ?, 'distinct_people', 1.0, 'Dismissed by curator as distinct people.', ?)
                    """,
                    (a_id, b_id, 1 if dismissed else 0),
                )
        return self.get_doppelganger_audit(a_id, b_id) or {}

    def get_doppelganger_audit(self, actor_a_id: int, actor_b_id: int) -> dict[str, Any] | None:
        a_id, b_id = (min(int(actor_a_id), int(actor_b_id)), max(int(actor_a_id), int(actor_b_id)))
        with self._lock:
            r = self.conn.execute(
                "SELECT * FROM doppelganger_audits WHERE actor_a_id = ? AND actor_b_id = ?",
                (a_id, b_id),
            ).fetchone()
            if not r:
                return None
            d = dict(r)
            d["evidence_for"] = json.loads(d.pop("evidence_for_json", "[]") or "[]")
            d["evidence_against"] = json.loads(d.pop("evidence_against_json", "[]") or "[]")
            d["dismissed"] = bool(d.get("dismissed"))
            return d

    def list_doppelganger_audits(self, archive: str | None = None) -> dict[tuple[int, int], dict[str, Any]]:
        with self._lock:
            if archive and archive != "all":
                rows = self.conn.execute(
                    """
                    SELECT da.*
                    FROM doppelganger_audits da
                    JOIN actors a ON a.actor_id = da.actor_a_id
                    WHERE a.archive = ?
                    """,
                    (archive,),
                ).fetchall()
            else:
                rows = self.conn.execute("SELECT * FROM doppelganger_audits").fetchall()
            out: dict[tuple[int, int], dict[str, Any]] = {}
            for r in rows:
                d = dict(r)
                d["evidence_for"] = json.loads(d.pop("evidence_for_json", "[]") or "[]")
                d["evidence_against"] = json.loads(d.pop("evidence_against_json", "[]") or "[]")
                d["dismissed"] = bool(d.get("dismissed"))
                out[(int(d["actor_a_id"]), int(d["actor_b_id"]))] = d
            return out
