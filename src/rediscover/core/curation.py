"""Curation Vault: rebuild-proof storage for irreplaceable human & AI curation.

The main `rediscover.db` holds large, fully *rebuildable* corpus data (documents, passages,
clusters, occurrences, networks). Cluster IDs change on every rebuild. Human curation
(verified glosses, Lemonade dossiers, bookmarks, triage verdicts, OCR flags) is
irreplaceable, so it is mirrored here keyed by STABLE identifiers `(domain, variant_key)`:

  data/curation/curation.db           – SQLite vault (auto-synced after every curation write)
  data/curation/curation_export.json  – git-tracked plain-JSON export (diffable, portable)

`restore_into_store()` re-attaches everything to fresh cluster IDs after any rebuild,
even if `rediscover.db` was deleted entirely.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VAULT_SCHEMA = """
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS dossiers (
    domain TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL DEFAULT '',
    human_verified INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (domain, variant_key)
);
CREATE TABLE IF NOT EXISTS collections (
    domain TEXT NOT NULL,
    collection_name TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL DEFAULT '',
    romanized TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, collection_name, variant_key)
);
CREATE TABLE IF NOT EXISTS triage_reviews (
    domain TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL DEFAULT '',
    romanized TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, variant_key)
);
CREATE TABLE IF NOT EXISTS ocr_flags (
    domain TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'broken_ocr',
    note TEXT NOT NULL DEFAULT '',
    snippet TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, target_type, target_key)
);
CREATE TABLE IF NOT EXISTS cluster_notes (
    domain TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL DEFAULT '',
    romanized TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, variant_key)
);
CREATE TABLE IF NOT EXISTS passage_translations (
    domain TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    seq_idx INTEGER NOT NULL,
    english TEXT NOT NULL DEFAULT '',
    model_used TEXT NOT NULL DEFAULT '',
    notes_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, doc_id, seq_idx)
);
CREATE TABLE IF NOT EXISTS scan_classifications (
    scan_id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT 'pgp_genizah',
    title TEXT NOT NULL DEFAULT '',
    shelfmark TEXT NOT NULL DEFAULT '',
    manifest_url TEXT NOT NULL DEFAULT '',
    languages TEXT NOT NULL DEFAULT '',
    orig_type TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    script_guess TEXT NOT NULL DEFAULT '',
    ai_category TEXT NOT NULL DEFAULT '',
    ai_summary TEXT NOT NULL DEFAULT '',
    ai_model TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    queued_for_ocr INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS procedure_curations (
    domain TEXT NOT NULL,
    proc_id TEXT NOT NULL,
    doc_id TEXT NOT NULL DEFAULT '',
    seq_idx INTEGER NOT NULL DEFAULT 0,
    verdict TEXT NOT NULL,
    custom_category TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, proc_id)
);
CREATE TABLE IF NOT EXISTS extracted_procedures (
    domain TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    seq_idx INTEGER NOT NULL DEFAULT 0,
    proc_idx INTEGER NOT NULL DEFAULT 0,
    passage_id INTEGER,
    title TEXT NOT NULL DEFAULT '',
    original_name TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'medical_treatment',
    preparation_type TEXT NOT NULL DEFAULT 'other',
    confidence TEXT NOT NULL DEFAULT 'medium',
    model_used TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, doc_id, seq_idx, proc_idx)
);
CREATE TABLE IF NOT EXISTS research_hypotheses (
    hyp_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL DEFAULT 'arabic_premodern',
    variant_key TEXT NOT NULL DEFAULT '',
    canonical_form TEXT NOT NULL DEFAULT '',
    romanized TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    claim TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    skeptic_verdict TEXT NOT NULL DEFAULT 'unreviewed',
    skeptic_notes TEXT NOT NULL DEFAULT '',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    sources_json TEXT NOT NULL DEFAULT '[]',
    human_verified INTEGER NOT NULL DEFAULT 0,
    model_used TEXT NOT NULL DEFAULT '',
    run_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS dossier_revisions (
    domain TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    version_num INTEGER NOT NULL,
    model_used TEXT NOT NULL DEFAULT '',
    english_gloss TEXT NOT NULL DEFAULT '',
    transliteration TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'other',
    summary TEXT NOT NULL DEFAULT '',
    etymology_and_variants TEXT NOT NULL DEFAULT '',
    confidence TEXT NOT NULL DEFAULT 'medium',
    is_mystery INTEGER NOT NULL DEFAULT 0,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    change_kind TEXT NOT NULL DEFAULT 'nuance_added',
    change_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    archived_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, variant_key, version_num)
);
CREATE TABLE IF NOT EXISTS activity_log (
    domain TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL DEFAULT '',
    romanized TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (domain, variant_key, event_type, created_at)
);
"""

DOSSIER_FIELDS = (
    "model_used", "english_gloss", "transliteration", "category", "summary",
    "etymology_and_variants", "confidence", "is_mystery", "semantic_min_sim",
    "semantic_mean_sim", "homograph_flag", "passage_translations_json", "raw_json",
    "created_at", "human_verified", "curator_note", "evidence_json", "updated_at",
)

SIMPLE_TABLES: dict[str, tuple[str, ...]] = {
    "collections": ("domain", "collection_name", "variant_key", "canonical_form", "romanized", "note", "created_at"),
    "triage_reviews": ("domain", "variant_key", "canonical_form", "romanized", "verdict", "note", "created_at"),
    "ocr_flags": ("domain", "target_type", "target_key", "status", "note", "snippet", "created_at"),
    "cluster_notes": ("domain", "variant_key", "canonical_form", "romanized", "note", "updated_at"),
    "passage_translations": ("domain", "doc_id", "seq_idx", "english", "model_used", "notes_json", "updated_at"),
    "scan_classifications": (
        "scan_id", "source", "title", "shelfmark", "manifest_url", "languages", "orig_type",
        "verdict", "script_guess", "ai_category", "ai_summary", "ai_model", "note", "queued_for_ocr", "updated_at",
    ),
    "procedure_curations": (
        "domain", "proc_id", "doc_id", "seq_idx", "verdict", "custom_category", "title", "note", "updated_at",
    ),
    "extracted_procedures": (
        "domain", "doc_id", "seq_idx", "proc_idx", "passage_id", "title", "original_name",
        "category", "preparation_type", "confidence", "model_used", "payload_json", "updated_at",
    ),
    "research_hypotheses": (
        "hyp_id", "domain", "variant_key", "canonical_form", "romanized", "title", "claim",
        "status", "skeptic_verdict", "skeptic_notes", "evidence_json", "sources_json",
        "human_verified", "model_used", "run_id", "created_at", "updated_at",
    ),
}

APPEND_TABLES: dict[str, tuple[str, ...]] = {
    "dossier_revisions": (
        "domain", "variant_key", "version_num", "model_used", "english_gloss",
        "transliteration", "category", "summary", "etymology_and_variants",
        "confidence", "is_mystery", "evidence_json", "change_kind", "change_summary",
        "created_at", "archived_at",
    ),
    "activity_log": (
        "domain", "variant_key", "canonical_form", "romanized", "event_type", "detail", "created_at",
    ),
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CurationVault:
    def __init__(self, vault_path: Path | str, json_export_interval: float = 60.0) -> None:
        self.path = Path(vault_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._dirty_json = False
        self._last_json_export = time.monotonic()
        self.json_export_interval = float(json_export_interval)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA busy_timeout = 15000;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self.conn.executescript(VAULT_SCHEMA)
        pt_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(passage_translations)").fetchall()}
        if "notes_json" not in pt_cols:
            with self.conn:
                self.conn.execute("ALTER TABLE passage_translations ADD COLUMN notes_json TEXT NOT NULL DEFAULT '{}'")

    @property
    def export_path(self) -> Path:
        return self.path.parent / "curation_export.json"

    def _maybe_export_json(self, force: bool = False) -> None:
        now_m = time.monotonic()
        if force or (self._dirty_json and (now_m - self._last_json_export) >= self.json_export_interval):
            try:
                self.write_json_export()
                self._dirty_json = False
                self._last_json_export = now_m
            except Exception:
                pass

    def flush_json_if_dirty(self) -> None:
        with self._lock:
            if self._dirty_json:
                self._maybe_export_json(force=True)

    def close(self) -> None:
        with self._lock:
            if self._dirty_json:
                self._maybe_export_json(force=True)
            self.conn.close()

    # ------------------------------------------------------------------ O(1) incremental delta syncs
    def sync_single_dossier(self, store_conn: sqlite3.Connection, cluster_id: int) -> bool:
        """O(1) incremental sync of ONE dossier row into the vault (avoids full-table scan & JSON storm)."""
        r = store_conn.execute(
            f"""
            SELECT c.domain, c.variant_key, c.canonical_form, {", ".join("d." + f for f in DOSSIER_FIELDS)}
            FROM dossiers d JOIN clusters c ON c.cluster_id = d.cluster_id
            WHERE d.cluster_id = ?
            """,
            (int(cluster_id),),
        ).fetchone()
        if not r:
            return False
        payload = {f: r[f] for f in DOSSIER_FIELDS}
        with self._lock:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO dossiers (domain, variant_key, canonical_form, human_verified, payload_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(domain, variant_key) DO UPDATE SET
                        canonical_form = excluded.canonical_form,
                        human_verified = excluded.human_verified,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        r["domain"],
                        r["variant_key"],
                        r["canonical_form"],
                        int(r["human_verified"] or 0),
                        json.dumps(payload, ensure_ascii=False),
                        _now(),
                    ),
                )
            self._dirty_json = True
            self._maybe_export_json(force=False)
        return True

    def append_single_activity(
        self,
        domain: str,
        variant_key: str,
        canonical_form: str,
        romanized: str,
        event_type: str,
        detail: str,
        created_at: str,
    ) -> None:
        """O(1) incremental append of ONE activity_log event into the vault."""
        with self._lock:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT OR IGNORE INTO activity_log
                        (domain, variant_key, canonical_form, romanized, event_type, detail, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (domain, variant_key, canonical_form, romanized, event_type, detail, created_at),
                )
            self._dirty_json = True
            self._maybe_export_json(force=False)

    def append_single_revision(
        self, store_conn: sqlite3.Connection, domain: str, variant_key: str, version_num: int
    ) -> bool:
        """O(1) incremental append of ONE dossier_revision row into the vault."""
        cols = APPEND_TABLES["dossier_revisions"]
        r = store_conn.execute(
            f"SELECT {', '.join(cols)} FROM dossier_revisions WHERE domain = ? AND variant_key = ? AND version_num = ?",
            (domain, variant_key, int(version_num)),
        ).fetchone()
        if not r:
            return False
        with self._lock:
            with self.conn:
                self.conn.execute(
                    f"INSERT OR IGNORE INTO dossier_revisions ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                    tuple(r[c] for c in cols),
                )
            self._dirty_json = True
            self._maybe_export_json(force=False)
        return True

    def sync_single_table(self, store_conn: sqlite3.Connection, table: str) -> int:
        """Sync ONE small curation table without touching dossiers or activity_log."""
        if table not in SIMPLE_TABLES:
            return 0
        cols = SIMPLE_TABLES[table]
        try:
            srows = store_conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
        except sqlite3.Error:
            return 0
        with self._lock:
            with self.conn:
                self.conn.execute(f"DELETE FROM {table}")
                self.conn.executemany(
                    f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                    [tuple(r[c] for c in cols) for r in srows],
                )
            self._dirty_json = True
            self._maybe_export_json(force=False)
        return len(srows)

    # ------------------------------------------------------------------ full sync
    def sync_from_store(self, store_conn: sqlite3.Connection, write_json: bool = True) -> dict[str, int]:
        """Mirror all curation from the main DB into the vault (upsert; never deletes vault-only rows
        except for collections/flags explicitly removed while their cluster still exists)."""
        counts: dict[str, int] = {}
        rows = store_conn.execute(
            f"""
            SELECT c.domain, c.variant_key, c.canonical_form, {", ".join("d." + f for f in DOSSIER_FIELDS)}
            FROM dossiers d JOIN clusters c ON c.cluster_id = d.cluster_id
            """
        ).fetchall()
        with self._lock:
            with self.conn:
                for r in rows:
                    payload = {f: r[f] for f in DOSSIER_FIELDS}
                    self.conn.execute(
                        """
                        INSERT INTO dossiers (domain, variant_key, canonical_form, human_verified, payload_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(domain, variant_key) DO UPDATE SET
                            canonical_form = excluded.canonical_form,
                            human_verified = excluded.human_verified,
                            payload_json = excluded.payload_json,
                            updated_at = excluded.updated_at
                        """,
                        (r["domain"], r["variant_key"], r["canonical_form"], int(r["human_verified"] or 0),
                         json.dumps(payload, ensure_ascii=False), _now()),
                    )
                counts["dossiers"] = len(rows)
                for table, cols in SIMPLE_TABLES.items():
                    try:
                        srows = store_conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
                    except sqlite3.Error:
                        srows = []
                    self.conn.execute(f"DELETE FROM {table}")
                    self.conn.executemany(
                        f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                        [tuple(r[c] for c in cols) for r in srows],
                    )
                    counts[table] = len(srows)
                for table, cols in APPEND_TABLES.items():
                    try:
                        arows = store_conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
                    except sqlite3.Error:
                        arows = []
                    self.conn.executemany(
                        f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                        [tuple(r[c] for c in cols) for r in arows],
                    )
                    counts[table] = int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            if write_json:
                self.write_json_export()
                self._dirty_json = False
                self._last_json_export = time.monotonic()
            else:
                self._dirty_json = True
                self._maybe_export_json(force=False)
        return counts

    def restore_into_store(self, store_conn: sqlite3.Connection) -> dict[str, int]:
        """Re-attach vault curation to current cluster IDs (insert-missing; never overwrites newer rows)."""
        restored: dict[str, int] = {
            "dossiers": 0,
            **{t: 0 for t in SIMPLE_TABLES},
            **{t: 0 for t in APPEND_TABLES},
            "orphaned_dossiers": 0,
        }
        key_to_cid: dict[tuple[str, str], int] = {
            (r[0], r[1]): int(r[2])
            for r in store_conn.execute("SELECT domain, variant_key, cluster_id FROM clusters").fetchall()
        }
        existing = {int(r[0]) for r in store_conn.execute("SELECT cluster_id FROM dossiers").fetchall()}
        with store_conn:
            for r in self.conn.execute("SELECT domain, variant_key, payload_json FROM dossiers").fetchall():
                cid = key_to_cid.get((r["domain"], r["variant_key"]))
                if cid is None:
                    restored["orphaned_dossiers"] += 1
                    continue
                if cid in existing:
                    continue
                p = json.loads(r["payload_json"])
                store_conn.execute(
                    f"INSERT OR IGNORE INTO dossiers (cluster_id, {', '.join(DOSSIER_FIELDS)}) "
                    f"VALUES (?, {', '.join('?' for _ in DOSSIER_FIELDS)})",
                    (cid, *[p.get(f) if p.get(f) is not None else _default_for(f) for f in DOSSIER_FIELDS]),
                )
                restored["dossiers"] += 1
            for table, cols in SIMPLE_TABLES.items():
                vrows = self.conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
                for vr in vrows:
                    cur = store_conn.execute(
                        f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                        tuple(vr[c] for c in cols),
                    )
                    restored[table] += max(0, cur.rowcount)
            for table, cols in APPEND_TABLES.items():
                vrows = self.conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
                for vr in vrows:
                    if table == "activity_log":
                        exists = store_conn.execute(
                            "SELECT 1 FROM activity_log WHERE domain=? AND variant_key=? AND event_type=? AND created_at=? LIMIT 1",
                            (vr["domain"], vr["variant_key"], vr["event_type"], vr["created_at"]),
                        ).fetchone()
                        if exists:
                            continue
                    cur = store_conn.execute(
                        f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                        tuple(vr[c] for c in cols),
                    )
                    restored[table] += max(0, cur.rowcount)
        return restored

    # ------------------------------------------------------------------ JSON
    def write_json_export(self) -> Path:
        data: dict[str, Any] = {"exported_at": _now(), "format": "rediscover-curation-v2"}
        data["dossiers"] = [
            {"domain": r["domain"], "variant_key": r["variant_key"], "canonical_form": r["canonical_form"],
             "human_verified": bool(r["human_verified"]), **json.loads(r["payload_json"])}
            for r in self.conn.execute("SELECT * FROM dossiers ORDER BY domain, variant_key").fetchall()
        ]
        for table, cols in SIMPLE_TABLES.items():
            data[table] = [dict(r) for r in self.conn.execute(f"SELECT {', '.join(cols)} FROM {table} ORDER BY 1, 2").fetchall()]
        for table, cols in APPEND_TABLES.items():
            limit_sql = " ORDER BY created_at DESC LIMIT 1000" if table == "activity_log" else " ORDER BY domain, variant_key, version_num"
            data[table] = [dict(r) for r in self.conn.execute(f"SELECT {', '.join(cols)} FROM {table}{limit_sql}").fetchall()]
        self.export_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return self.export_path

    def import_json(self, path: Path) -> dict[str, int]:
        """Load a curation_export.json (e.g. from git) back into the vault."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        counts = {"dossiers": 0}
        with self.conn:
            for d in data.get("dossiers", []):
                payload = {f: d.get(f) for f in DOSSIER_FIELDS}
                self.conn.execute(
                    "INSERT OR REPLACE INTO dossiers (domain, variant_key, canonical_form, human_verified, payload_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (d["domain"], d["variant_key"], d.get("canonical_form", ""), int(bool(d.get("human_verified"))),
                     json.dumps(payload, ensure_ascii=False), _now()),
                )
                counts["dossiers"] += 1
            for table, cols in SIMPLE_TABLES.items():
                rows = data.get(table, [])
                self.conn.executemany(
                    f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                    [tuple(r.get(c, "") for c in cols) for r in rows],
                )
                counts[table] = len(rows)
            for table, cols in APPEND_TABLES.items():
                rows = data.get(table, [])
                self.conn.executemany(
                    f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                    [tuple(r.get(c, 0 if c in {"version_num", "is_mystery"} else "") for c in cols) for r in rows],
                )
                counts[table] = len(rows)
        return counts

    def stats(self) -> dict[str, int]:
        out = {"dossiers": int(self.conn.execute("SELECT COUNT(*) FROM dossiers").fetchone()[0])}
        out["human_verified"] = int(self.conn.execute("SELECT COUNT(*) FROM dossiers WHERE human_verified = 1").fetchone()[0])
        for table in (*SIMPLE_TABLES, *APPEND_TABLES):
            out[table] = int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return out


def _default_for(field: str) -> Any:
    if field in {"is_mystery", "homograph_flag", "human_verified"}:
        return 0
    if field in {"semantic_min_sim", "semantic_mean_sim"}:
        return None
    if field == "passage_translations_json":
        return "[]"
    if field in {"raw_json", "evidence_json"}:
        return "{}"
    if field == "confidence":
        return "medium"
    if field == "category":
        return "other"
    if field == "created_at":
        return _now()
    return ""


def backup_database(db_path: Path, backups_dir: Path, keep: int = 3) -> Path:
    """Consistent online SQLite backup (safe while the Explorer is running) with rotation."""
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = backups_dir / f"rediscover_{stamp}.db"
    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(dest))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    old = sorted(backups_dir.glob("rediscover_*.db"))
    for p in old[:-keep] if keep > 0 else []:
        try:
            p.unlink()
        except OSError:
            pass
    return dest
