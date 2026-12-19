"""SQLite (+ FTS5) persistence layer for Rediscover."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from rediscover.core.crosslinks import find_english_crosslinks, prepare_crosslink_candidates
from rediscover.core.disciplines import infer_document_discipline
from rediscover.core.models import ClusterRecord, DocumentRecord, OccurrenceRecord, PassageRecord
from rediscover.core.quality import score_ocr_noise
from rediscover.domains.arabic_premodern.rasm import romanize_arabic
from rediscover.domains.greek_ancient.normalizer import romanize_greek

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    uri TEXT NOT NULL,
    title TEXT NOT NULL,
    author TEXT NOT NULL DEFAULT '',
    date_ah INTEGER,
    region TEXT NOT NULL DEFAULT '',
    genre TEXT NOT NULL DEFAULT '',
    domain TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'openiti',
    discipline TEXT NOT NULL DEFAULT '',
    token_count INTEGER NOT NULL DEFAULT 0,
    community_id INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS passages (
    passage_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    seq_idx INTEGER NOT NULL,
    heading TEXT NOT NULL DEFAULT '',
    page_ref TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL,
    UNIQUE(doc_id, seq_idx)
);

CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
    raw_text,
    content='passages',
    content_rowid='passage_id'
);

CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
    INSERT INTO passages_fts(rowid, raw_text) VALUES (new.passage_id, new.raw_text);
END;

CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
    INSERT INTO passages_fts(passages_fts, rowid, raw_text) VALUES ('delete', old.passage_id, old.raw_text);
END;

CREATE TABLE IF NOT EXISTS clusters (
    cluster_id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL,
    variant_forms_json TEXT NOT NULL,
    doc_count INTEGER NOT NULL,
    total_occurrences INTEGER NOT NULL,
    idf_score REAL NOT NULL,
    near_known_flag INTEGER NOT NULL DEFAULT 0,
    near_known_match TEXT NOT NULL DEFAULT '',
    max_context_sim REAL NOT NULL DEFAULT 0.0,
    mean_context_sim REAL NOT NULL DEFAULT 0.0,
    attestation_kind TEXT NOT NULL DEFAULT 'independent',
    community_id INTEGER,
    status TEXT NOT NULL DEFAULT 'candidate',
    UNIQUE(domain, variant_key)
);

CREATE INDEX IF NOT EXISTS idx_clusters_domain_docs ON clusters(domain, doc_count DESC, idf_score DESC);
CREATE INDEX IF NOT EXISTS idx_clusters_kind ON clusters(domain, attestation_kind, near_known_flag);

CREATE TABLE IF NOT EXISTS occurrences (
    occ_id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id INTEGER NOT NULL REFERENCES clusters(cluster_id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    passage_id INTEGER NOT NULL REFERENCES passages(passage_id) ON DELETE CASCADE,
    surface_form TEXT NOT NULL,
    normalized_form TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    context_before TEXT NOT NULL,
    context_after TEXT NOT NULL,
    bbox_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_occ_cluster ON occurrences(cluster_id);
CREATE INDEX IF NOT EXISTS idx_occ_doc ON occurrences(doc_id);
CREATE INDEX IF NOT EXISTS idx_occ_passage ON occurrences(passage_id);

CREATE TABLE IF NOT EXISTS doc_edges (
    domain TEXT NOT NULL,
    src_doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    dst_doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    weight REAL NOT NULL,
    shared_cluster_count INTEGER NOT NULL,
    independent_shared INTEGER NOT NULL DEFAULT 0,
    reuse_shared INTEGER NOT NULL DEFAULT 0,
    edge_type TEXT NOT NULL DEFAULT 'independent',
    top_terms_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (domain, src_doc_id, dst_doc_id)
);

CREATE TABLE IF NOT EXISTS cluster_edges (
    domain TEXT NOT NULL,
    src_cluster_id INTEGER NOT NULL REFERENCES clusters(cluster_id) ON DELETE CASCADE,
    dst_cluster_id INTEGER NOT NULL REFERENCES clusters(cluster_id) ON DELETE CASCADE,
    weight REAL NOT NULL,
    co_passage_count INTEGER NOT NULL,
    co_doc_count INTEGER NOT NULL,
    PRIMARY KEY (domain, src_cluster_id, dst_cluster_id)
);

CREATE TABLE IF NOT EXISTS dossiers (
    cluster_id INTEGER PRIMARY KEY REFERENCES clusters(cluster_id) ON DELETE CASCADE,
    model_used TEXT NOT NULL,
    english_gloss TEXT NOT NULL DEFAULT '',
    transliteration TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'other',
    summary TEXT NOT NULL DEFAULT '',
    etymology_and_variants TEXT NOT NULL DEFAULT '',
    confidence TEXT NOT NULL DEFAULT 'medium',
    is_mystery INTEGER NOT NULL DEFAULT 0,
    semantic_min_sim REAL,
    semantic_mean_sim REAL,
    homograph_flag INTEGER NOT NULL DEFAULT 0,
    passage_translations_json TEXT NOT NULL DEFAULT '[]',
    raw_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ocr_flags (
    domain TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'broken_ocr',
    note TEXT NOT NULL DEFAULT '',
    snippet TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (domain, target_type, target_key)
);

CREATE TABLE IF NOT EXISTS collections (
    domain TEXT NOT NULL DEFAULT 'arabic_premodern',
    collection_name TEXT NOT NULL,
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL DEFAULT '',
    romanized TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (domain, collection_name, variant_key)
);

CREATE TABLE IF NOT EXISTS triage_reviews (
    domain TEXT NOT NULL DEFAULT 'arabic_premodern',
    variant_key TEXT NOT NULL,
    canonical_form TEXT NOT NULL DEFAULT '',
    romanized TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (domain, variant_key)
);
"""


class RediscoverStore:
    def __init__(self, db_path: Path | str, enable_vault: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA busy_timeout = 15000;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self.conn.executescript(SCHEMA_SQL)
        self._ensure_columns()
        self.vault = None
        if enable_vault:
            from rediscover.core.curation import CurationVault

            self.vault = CurationVault(self.db_path.parent / "curation" / "curation.db")
            self._auto_restore_curation()

    # ------------------------------------------------------------- curation vault
    def _auto_restore_curation(self) -> None:
        """If the main DB is missing curation that the rebuild-proof vault holds, re-attach it."""
        if self.vault is None:
            return
        try:
            vstats = self.vault.stats()
            if not any(vstats.values()):
                return
            main_dossiers = int(self.conn.execute("SELECT COUNT(*) FROM dossiers").fetchone()[0])
            main_cols = int(self.conn.execute("SELECT COUNT(*) FROM collections").fetchone()[0])
            main_tri = int(self.conn.execute("SELECT COUNT(*) FROM triage_reviews").fetchone()[0])
            main_notes = int(self.conn.execute("SELECT COUNT(*) FROM cluster_notes").fetchone()[0])
            main_revs = int(self.conn.execute("SELECT COUNT(*) FROM dossier_revisions").fetchone()[0])
            main_act = int(self.conn.execute("SELECT COUNT(*) FROM activity_log").fetchone()[0])
            main_ptrans = int(self.conn.execute("SELECT COUNT(*) FROM passage_translations").fetchone()[0])
            main_scans = int(self.conn.execute("SELECT COUNT(*) FROM scan_classifications").fetchone()[0])
            main_procs = int(self.conn.execute("SELECT COUNT(*) FROM procedure_curations").fetchone()[0])
            if (
                main_dossiers < vstats.get("dossiers", 0)
                or main_cols < vstats.get("collections", 0)
                or main_tri < vstats.get("triage_reviews", 0)
                or main_notes < vstats.get("cluster_notes", 0)
                or main_revs < vstats.get("dossier_revisions", 0)
                or main_act < vstats.get("activity_log", 0)
                or main_ptrans < vstats.get("passage_translations", 0)
                or main_scans < vstats.get("scan_classifications", 0)
                or main_procs < vstats.get("procedure_curations", 0)
            ):
                self.vault.restore_into_store(self.conn)
        except sqlite3.Error:
            pass

    def _after_curation_write(
        self,
        *,
        dossier_cluster_id: int | None = None,
        table: str | None = None,
        activity_row: tuple[str, str, str, str, str, str, str] | None = None,
        revision_key: tuple[str, str, int] | None = None,
    ) -> None:
        if self.vault is None:
            return
        try:
            if dossier_cluster_id is not None:
                self.vault.sync_single_dossier(self.conn, dossier_cluster_id)
            elif activity_row is not None:
                self.vault.append_single_activity(*activity_row)
            elif revision_key is not None:
                self.vault.append_single_revision(self.conn, *revision_key)
            elif table is not None:
                self.vault.sync_single_table(self.conn, table)
            else:
                self.vault.sync_from_store(self.conn, write_json=False)
        except sqlite3.Error:
            pass

    def restore_curation(self) -> dict[str, int]:
        if self.vault is None:
            return {}
        return self.vault.restore_into_store(self.conn)

    def sync_curation(self) -> dict[str, int]:
        if self.vault is None:
            return {}
        return self.vault.sync_from_store(self.conn)

    def _ensure_columns(self) -> None:
        """Non-destructive migration for Phase 1 DBs upgraded to later phases."""
        for table, col_def in (
            ("documents", "community_id INTEGER"),
            ("documents", "date_ce INTEGER"),
            ("clusters", "community_id INTEGER"),
            ("clusters", "dict_status TEXT NOT NULL DEFAULT 'unchecked'"),
            ("clusters", "dict_meta_json TEXT NOT NULL DEFAULT '{}'"),
            ("dossiers", "human_verified INTEGER NOT NULL DEFAULT 0"),
            ("dossiers", "curator_note TEXT NOT NULL DEFAULT ''"),
            ("dossiers", "evidence_json TEXT NOT NULL DEFAULT '{}'"),
            ("dossiers", "updated_at TEXT NOT NULL DEFAULT ''"),
            ("documents", "discipline TEXT NOT NULL DEFAULT ''"),
        ):
            cols = {
                r["name"]
                for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            col_name = col_def.split()[0]
            if col_name not in cols:
                with self.conn:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")
        with self.conn:
            # Backfill missing document disciplines deterministically
            empty_disc = self.conn.execute(
                "SELECT doc_id, title, author, genre, source_type, domain FROM documents WHERE discipline = '' OR discipline IS NULL"
            ).fetchall()
            if empty_disc:
                self.conn.executemany(
                    "UPDATE documents SET discipline = ? WHERE doc_id = ?",
                    [
                        (
                            infer_document_discipline(
                                doc_id=str(r["doc_id"]),
                                title=str(r["title"] or ""),
                                author=str(r["author"] or ""),
                                genre=str(r["genre"] or ""),
                                source_type=str(r["source_type"] or ""),
                                domain=str(r["domain"] or ""),
                            ),
                            r["doc_id"],
                        )
                        for r in empty_disc
                    ],
                )
            # Unified Common-Era chronology: Arabic rows store Hijri years in date_ah; all others store CE/BCE.
            self.conn.execute(
                """
                UPDATE documents SET date_ce = CASE
                    WHEN domain = 'arabic_premodern' AND date_ah IS NOT NULL AND date_ah > 0
                        THEN CAST(ROUND(622 + date_ah * 0.9702) AS INTEGER)
                    WHEN domain = 'arabic_premodern' THEN NULL
                    ELSE date_ah END
                WHERE date_ce IS NULL AND date_ah IS NOT NULL
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS computed_cache (
                    cache_key TEXT PRIMARY KEY,
                    signature TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS explicit_synonyms (
                    syn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    cluster_id INTEGER,
                    anchor_form TEXT NOT NULL DEFAULT '',
                    language TEXT NOT NULL,
                    foreign_form TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    passage_id INTEGER,
                    context TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_syn_cluster ON explicit_synonyms(cluster_id)")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_syn_domain ON explicit_synonyms(domain, language)")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS activity_log (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    variant_key TEXT NOT NULL,
                    canonical_form TEXT NOT NULL DEFAULT '',
                    romanized TEXT NOT NULL DEFAULT '',
                    event_type TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_act_created ON activity_log(created_at DESC)")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_act_key ON activity_log(domain, variant_key, event_type)")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cluster_notes (
                    domain TEXT NOT NULL,
                    variant_key TEXT NOT NULL,
                    canonical_form TEXT NOT NULL DEFAULT '',
                    romanized TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (domain, variant_key)
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dossier_revisions (
                    rev_id INTEGER PRIMARY KEY AUTOINCREMENT,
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
                    archived_at TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(domain, variant_key, version_num)
                )
                """
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_rev_key ON dossier_revisions(domain, variant_key, version_num DESC)")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS passage_translations (
                    domain TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    seq_idx INTEGER NOT NULL,
                    english TEXT NOT NULL DEFAULT '',
                    model_used TEXT NOT NULL DEFAULT '',
                    notes_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (domain, doc_id, seq_idx)
                )
                """
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_ptrans_doc ON passage_translations(domain, doc_id)")
            pt_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(passage_translations)").fetchall()}
            if "notes_json" not in pt_cols:
                self.conn.execute("ALTER TABLE passage_translations ADD COLUMN notes_json TEXT NOT NULL DEFAULT '{}'")
            self.conn.execute(
                """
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
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS procedure_curations (
                    domain TEXT NOT NULL,
                    proc_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL DEFAULT '',
                    seq_idx INTEGER NOT NULL DEFAULT 0,
                    verdict TEXT NOT NULL,
                    custom_category TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (domain, proc_id)
                )
                """
            )
            self.conn.execute(
                """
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
                    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                    PRIMARY KEY (domain, doc_id, seq_idx, proc_idx)
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ext_proc_dom_cat ON extracted_procedures(domain, category, updated_at DESC)"
            )
            self.conn.execute(
                """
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
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_hyp_status ON research_hypotheses(domain, status, updated_at DESC)")

    # ------------------------------------------------------------- computed cache
    def corpus_signature(self, domain: str | None = None) -> str:
        """Corpus-only fingerprint (documents, clusters, dict statuses) — unaffected by dossier writes!"""
        if domain:
            r = self.conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(cluster_id), 0) FROM clusters WHERE domain = ?",
                (domain,),
            ).fetchone()
            doc_cnt = self.conn.execute(
                "SELECT COUNT(*) FROM documents WHERE domain = ?", (domain,)
            ).fetchone()[0]
            ds = self.conn.execute(
                "SELECT COUNT(*) FROM clusters WHERE domain = ? AND dict_status NOT IN ('unchecked', 'in_classical_dict')",
                (domain,),
            ).fetchone()[0]
            return f"{domain}:docs={doc_cnt}:cl={r[0]}:{r[1]}:dict={ds}"
        parts = [
            f"{r[0]}:{r[1]}:{r[2]}"
            for r in self.conn.execute(
                "SELECT domain, COUNT(*), COALESCE(MAX(cluster_id), 0) FROM clusters GROUP BY domain ORDER BY domain"
            ).fetchall()
        ]
        ds = self.conn.execute(
            "SELECT COUNT(*) FROM clusters WHERE dict_status NOT IN ('unchecked', 'in_classical_dict')"
        ).fetchone()[0]
        return "|".join(parts) + f"|dict:{ds}"

    def cluster_signature(self) -> str:
        """Full fingerprint including dossier state (use `corpus_signature` when dossiers shouldn't bust cache)."""
        d = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM dossiers").fetchone()
        return self.corpus_signature() + f"|dos:{d[0]}:{d[1]}"

    def get_cached(self, key: str, signature: str) -> Any | None:
        row = self.conn.execute(
            "SELECT signature, payload_json FROM computed_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if row and row["signature"] == signature:
            return json.loads(row["payload_json"])
        return None

    def put_cached(self, key: str, signature: str, payload: Any) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO computed_cache (cache_key, signature, payload_json, created_at) "
                "VALUES (?, ?, ?, datetime('now'))",
                (key, signature, json.dumps(payload, ensure_ascii=False)),
            )

    def close(self) -> None:
        if self.vault is not None:
            try:
                self.vault.close()
            except Exception:
                pass
        self.conn.close()

    def upsert_ocr_flag(
        self,
        domain: str,
        target_type: str,
        target_key: str,
        status: str = "broken_ocr",
        note: str = "",
        snippet: str = "",
    ) -> dict[str, Any]:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO ocr_flags (domain, target_type, target_key, status, note, snippet, created_at)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(domain, target_type, target_key) DO UPDATE SET
                    status = excluded.status,
                    note = excluded.note,
                    snippet = CASE WHEN excluded.snippet != '' THEN excluded.snippet ELSE ocr_flags.snippet END,
                    created_at = datetime('now')
                """,
                (domain, target_type, target_key, status, note, snippet[:260]),
            )
        self._after_curation_write()
        return {
            "domain": domain,
            "target_type": target_type,
            "target_key": target_key,
            "status": status,
            "note": note,
            "snippet": snippet[:260],
        }

    def delete_ocr_flag(self, domain: str, target_type: str, target_key: str) -> bool:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM ocr_flags WHERE domain = ? AND target_type = ? AND target_key = ?",
                (domain, target_type, target_key),
            )
        self._after_curation_write()
        return cur.rowcount > 0

    def list_ocr_flags(
        self, domain: str = "arabic_premodern", target_type: str | None = None
    ) -> list[dict[str, Any]]:
        if target_type:
            rows = self.conn.execute(
                "SELECT * FROM ocr_flags WHERE domain = ? AND target_type = ? ORDER BY created_at DESC",
                (domain, target_type),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM ocr_flags WHERE domain = ? ORDER BY created_at DESC",
                (domain,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ocr_flags_map(self, domain: str = "arabic_premodern") -> dict[tuple[str, str], dict[str, Any]]:
        return {
            (r["target_type"], r["target_key"]): r
            for r in self.list_ocr_flags(domain=domain)
        }

    def sync_dictionary_statuses(
        self,
        dict_index: Any,
        domain: str = "arabic_premodern",
    ) -> dict[str, int]:
        """Classify all clusters in a domain against official dictionaries without rebuilding."""
        rows = self.conn.execute(
            "SELECT cluster_id, canonical_form, variant_key, variant_forms_json FROM clusters WHERE domain = ?",
            (domain,),
        ).fetchall()
        counts: dict[str, int] = {}
        updates: list[tuple[str, str, int]] = []
        for r in rows:
            cid = int(r["cluster_id"])
            vforms = json.loads(r["variant_forms_json"])
            res = dict_index.check_cluster(r["canonical_form"], r["variant_key"], vforms)
            status = res["dict_status"]
            # If initial lookup missed, also check raw unstripped surface forms from occurrences
            # (recovers loanwords whose initial ب/ك/ف/و was stripped during clustering, e.g. البرباريس -> برباريس)
            if status in {"unattested", "unrecorded_variant"}:
                surf_rows = self.conn.execute(
                    "SELECT surface_form FROM occurrences WHERE cluster_id = ? GROUP BY surface_form ORDER BY COUNT(*) DESC LIMIT 10",
                    (cid,),
                ).fetchall()
                raw_surfs = [str(sr["surface_form"]) for sr in surf_rows if sr["surface_form"]]
                if raw_surfs:
                    try:
                        res2 = dict_index.check_cluster(
                            r["canonical_form"],
                            r["variant_key"],
                            vforms,
                            raw_surface_forms=raw_surfs,
                        )
                        if res2.get("dict_status") not in {status, "unchecked"}:
                            res = res2
                            status = res["dict_status"]
                    except TypeError:
                        pass
            counts[status] = counts.get(status, 0) + 1
            updates.append((status, json.dumps(res, ensure_ascii=False), cid))
        with self.conn:
            self.conn.executemany(
                "UPDATE clusters SET dict_status = ?, dict_meta_json = ? WHERE cluster_id = ?",
                updates,
            )
        return counts

    def verify_dossier(
        self,
        cluster_id: int,
        english_gloss: str,
        category: str | None = None,
        is_mystery: bool | None = None,
        curator_note: str = "",
        human_verified: bool = True,
    ) -> dict[str, Any]:
        """Human-in-the-loop edit & verification of a cluster's English gloss and metadata."""
        existing = self.get_dossier(cluster_id)
        if existing:
            new_cat = category if category is not None else existing.get("category", "other")
            new_mys = (1 if is_mystery else 0) if is_mystery is not None else (1 if existing.get("is_mystery") else 0)
            with self.conn:
                self.conn.execute(
                    """
                    UPDATE dossiers
                    SET english_gloss = ?, category = ?, is_mystery = ?,
                        human_verified = ?, curator_note = ?
                    WHERE cluster_id = ?
                    """,
                    (english_gloss.strip(), new_cat, new_mys, 1 if human_verified else 0, curator_note.strip(), cluster_id),
                )
        else:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO dossiers (
                        cluster_id, model_used, english_gloss, category, is_mystery,
                        confidence, human_verified, curator_note
                    ) VALUES (?, 'human-curator', ?, ?, ?, 'high', ?, ?)
                    """,
                    (
                        cluster_id,
                        english_gloss.strip(),
                        category or "other",
                        1 if is_mystery else 0,
                        1 if human_verified else 0,
                        curator_note.strip(),
                    ),
                )
        self._after_curation_write()
        crow = self.conn.execute(
            "SELECT domain, variant_key, canonical_form FROM clusters WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        if crow:
            self.log_activity(
                domain=crow["domain"],
                variant_key=crow["variant_key"],
                event_type="verified",
                canonical_form=crow["canonical_form"],
                romanized=self._romanize_for_domain(crow["domain"], crow["canonical_form"]),
                detail=f"{english_gloss.strip()} ({category or (existing.get('category') if existing else 'other')})",
                dedupe_minutes=0,
            )
        return self.get_dossier(cluster_id) or {}

    def add_bookmark(
        self,
        domain: str,
        collection_name: str,
        variant_key: str,
        canonical_form: str = "",
        romanized: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        cname = collection_name.strip() or "Favorites"
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO collections (domain, collection_name, variant_key, canonical_form, romanized, note)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(domain, collection_name, variant_key) DO UPDATE SET
                    note = excluded.note,
                    created_at = datetime('now')
                """,
                (domain, cname, variant_key, canonical_form, romanized, note.strip()),
            )
        self._after_curation_write()
        self.log_activity(
            domain=domain,
            variant_key=variant_key,
            event_type="bookmarked",
            canonical_form=canonical_form,
            romanized=romanized,
            detail=f"Collection: {cname}" + (f" · {note.strip()}" if note.strip() else ""),
            dedupe_minutes=0,
        )
        return {"domain": domain, "collection_name": cname, "variant_key": variant_key}

    def remove_bookmark(self, domain: str, collection_name: str, variant_key: str) -> bool:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM collections WHERE domain = ? AND collection_name = ? AND variant_key = ?",
                (domain, collection_name, variant_key),
            )
        self._after_curation_write()
        return cur.rowcount > 0

    def list_collections(self, domain: str = "arabic_premodern") -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT col.collection_name, col.variant_key, col.canonical_form, col.romanized, col.note, col.created_at,
                   c.cluster_id, c.doc_count, c.dict_status, d.english_gloss, d.human_verified
            FROM collections col
            LEFT JOIN clusters c ON c.domain = col.domain AND c.variant_key = col.variant_key
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE col.domain = ?
            ORDER BY col.collection_name ASC, col.created_at DESC
            """,
            (domain,),
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            item = dict(r)
            item["human_verified"] = bool(item.get("human_verified"))
            grouped.setdefault(r["collection_name"], []).append(item)
        return [{"name": k, "count": len(v), "items": v} for k, v in grouped.items()]

    def record_triage_review(
        self,
        domain: str,
        variant_key: str,
        verdict: str,
        canonical_form: str = "",
        romanized: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO triage_reviews (domain, variant_key, canonical_form, romanized, verdict, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(domain, variant_key) DO UPDATE SET
                    verdict = excluded.verdict,
                    note = excluded.note,
                    created_at = datetime('now')
                """,
                (domain, variant_key, canonical_form, romanized, verdict, note.strip()),
            )
        self._after_curation_write()
        self.log_activity(
            domain=domain,
            variant_key=variant_key,
            event_type="triaged",
            canonical_form=canonical_form,
            romanized=romanized,
            detail=f"Verdict: {verdict}" + (f" · {note.strip()}" if note.strip() else ""),
            dedupe_minutes=0,
        )
        return self.get_triage_metrics(domain=domain)

    # ------------------------------------------------- research memory, notes & evolution
    def log_activity(
        self,
        domain: str,
        variant_key: str,
        event_type: str,
        canonical_form: str = "",
        romanized: str = "",
        detail: str = "",
        dedupe_minutes: int = 10,
    ) -> None:
        """Record a timestamped research action (debounced for repeated 'viewed' clicks)."""
        with self.conn:
            if dedupe_minutes > 0:
                recent = self.conn.execute(
                    """
                    SELECT event_id FROM activity_log
                    WHERE domain = ? AND variant_key = ? AND event_type = ?
                      AND created_at >= datetime('now', ?)
                    ORDER BY event_id DESC LIMIT 1
                    """,
                    (domain, variant_key, event_type, f"-{int(dedupe_minutes)} minutes"),
                ).fetchone()
                if recent:
                    self.conn.execute(
                        "UPDATE activity_log SET created_at = datetime('now'), detail = CASE WHEN ? != '' THEN ? ELSE detail END WHERE event_id = ?",
                        (detail, detail, int(recent["event_id"])),
                    )
                    ts_row = self.conn.execute(
                        "SELECT created_at, detail FROM activity_log WHERE event_id = ?", (int(recent["event_id"]),)
                    ).fetchone()
                    self._after_curation_write(
                        activity_row=(
                            domain,
                            variant_key,
                            canonical_form,
                            romanized,
                            event_type,
                            str(ts_row["detail"] if ts_row else detail)[:400],
                            str(ts_row["created_at"] if ts_row else ""),
                        )
                    )
                    return
            cur = self.conn.execute(
                """
                INSERT INTO activity_log (domain, variant_key, canonical_form, romanized, event_type, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                """,
                (domain, variant_key, canonical_form, romanized, event_type, detail[:400]),
            )
            ts_row = self.conn.execute(
                "SELECT created_at FROM activity_log WHERE event_id = ?", (int(cur.lastrowid),)
            ).fetchone()
        self._after_curation_write(
            activity_row=(
                domain,
                variant_key,
                canonical_form,
                romanized,
                event_type,
                detail[:400],
                str(ts_row["created_at"] if ts_row else ""),
            )
        )

    def _enrich_with_curation_tags(self, items: list[dict[str, Any]]) -> None:
        """Attach saved collection names, latest triage verdict, and note flag in batch."""
        if not items:
            return
        keys = sorted({str(it.get("variant_key") or "") for it in items if it.get("variant_key")})
        if not keys:
            for it in items:
                it.setdefault("collections", [])
                it.setdefault("triage_verdict", None)
                it.setdefault("has_note", False)
            return

        coll_map: dict[tuple[str, str], list[str]] = {}
        triage_map: dict[tuple[str, str], str] = {}
        note_set: set[tuple[str, str]] = set()
        # Chunk IN clauses safely for SQLite parameter limits
        for i in range(0, len(keys), 400):
            chunk = keys[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            for r in self.conn.execute(
                f"SELECT domain, variant_key, collection_name FROM collections WHERE variant_key IN ({ph})",
                chunk,
            ).fetchall():
                pair = (str(r["domain"]), str(r["variant_key"]))
                lst = coll_map.setdefault(pair, [])
                cname = str(r["collection_name"])
                if cname not in lst:
                    lst.append(cname)
            for r in self.conn.execute(
                f"SELECT domain, variant_key, verdict FROM triage_reviews WHERE variant_key IN ({ph})",
                chunk,
            ).fetchall():
                triage_map[(str(r["domain"]), str(r["variant_key"]))] = str(r["verdict"])
            for r in self.conn.execute(
                f"SELECT domain, variant_key FROM cluster_notes WHERE variant_key IN ({ph}) AND note != ''",
                chunk,
            ).fetchall():
                note_set.add((str(r["domain"]), str(r["variant_key"])))

        for it in items:
            pair = (str(it.get("domain") or ""), str(it.get("variant_key") or ""))
            it["collections"] = sorted(coll_map.get(pair, []))
            it["triage_verdict"] = triage_map.get(pair)
            it["has_note"] = pair in note_set

    def list_activity(
        self,
        domain: str | None = None,
        event_type: str | None = None,
        limit: int = 120,
    ) -> list[dict[str, Any]]:
        where = ["1=1"]
        params: list[Any] = []
        if domain:
            where.append("a.domain = ?")
            params.append(domain)
        if event_type:
            where.append("a.event_type = ?")
            params.append(event_type)
        params.append(limit)
        rows = self.conn.execute(
            f"""
            SELECT a.event_id, a.domain, a.variant_key, a.canonical_form, a.romanized,
                   a.event_type, a.detail, a.created_at,
                   c.cluster_id, c.doc_count, c.total_occurrences, c.dict_status, c.attestation_kind,
                   d.english_gloss, d.human_verified, d.confidence, d.is_mystery,
                   d.category, d.model_used, d.homograph_flag, d.updated_at AS dossier_updated_at
            FROM activity_log a
            LEFT JOIN clusters c ON c.domain = a.domain AND c.variant_key = a.variant_key
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE {' AND '.join(where)}
            ORDER BY a.created_at DESC, a.event_id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["human_verified"] = bool(item.get("human_verified"))
            item["is_mystery"] = bool(item.get("is_mystery"))
            item["homograph_flag"] = bool(item.get("homograph_flag"))
            out.append(item)
        self._enrich_with_curation_tags(out)
        return out

    def get_seen_map(self, domain: str) -> dict[str, str]:
        """Return {variant_key: last_activity_timestamp} for all inspected/worked clusters in a domain."""
        rows = self.conn.execute(
            """
            SELECT variant_key, MAX(created_at) AS last_at
            FROM activity_log
            WHERE domain = ?
            GROUP BY variant_key
            """,
            (domain,),
        ).fetchall()
        return {str(r["variant_key"]): str(r["last_at"]) for r in rows}

    def save_cluster_note(
        self,
        domain: str,
        variant_key: str,
        note: str,
        canonical_form: str = "",
        romanized: str = "",
    ) -> dict[str, Any]:
        cleaned = note.strip()
        with self.conn:
            if not cleaned:
                self.conn.execute(
                    "DELETE FROM cluster_notes WHERE domain = ? AND variant_key = ?",
                    (domain, variant_key),
                )
            else:
                self.conn.execute(
                    """
                    INSERT INTO cluster_notes (domain, variant_key, canonical_form, romanized, note, updated_at)
                    VALUES (?, ?, ?, ?, ?, datetime('now'))
                    ON CONFLICT(domain, variant_key) DO UPDATE SET
                        canonical_form = CASE WHEN excluded.canonical_form != '' THEN excluded.canonical_form ELSE cluster_notes.canonical_form END,
                        romanized = CASE WHEN excluded.romanized != '' THEN excluded.romanized ELSE cluster_notes.romanized END,
                        note = excluded.note,
                        updated_at = datetime('now')
                    """,
                    (domain, variant_key, canonical_form, romanized, cleaned),
                )
        self._after_curation_write()
        if cleaned:
            self.log_activity(
                domain=domain,
                variant_key=variant_key,
                event_type="note_saved",
                canonical_form=canonical_form,
                romanized=romanized,
                detail=cleaned[:140],
                dedupe_minutes=5,
            )
        return self.get_cluster_note(domain, variant_key) or {
            "domain": domain, "variant_key": variant_key, "note": "", "updated_at": ""
        }

    def get_cluster_note(self, domain: str, variant_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM cluster_notes WHERE domain = ? AND variant_key = ?",
            (domain, variant_key),
        ).fetchone()
        return dict(row) if row else None

    def archive_dossier_revision(
        self,
        domain: str,
        variant_key: str,
        old_dossier: dict[str, Any],
        change_kind: str = "nuance_added",
        change_summary: str = "",
    ) -> int:
        """Archive a previous dossier interpretation (called ONLY on substantive evolution)."""
        row = self.conn.execute(
            "SELECT COALESCE(MAX(version_num), 0) AS mx FROM dossier_revisions WHERE domain = ? AND variant_key = ?",
            (domain, variant_key),
        ).fetchone()
        next_ver = int(row["mx"]) + 1 if row else 1
        ev_str = old_dossier.get("evidence_json")
        if not isinstance(ev_str, str):
            ev_str = json.dumps(old_dossier.get("evidence_snapshot") or {}, ensure_ascii=False)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO dossier_revisions (
                    domain, variant_key, version_num, model_used, english_gloss,
                    transliteration, category, summary, etymology_and_variants,
                    confidence, is_mystery, evidence_json, change_kind, change_summary,
                    created_at, archived_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                """,
                (
                    domain,
                    variant_key,
                    next_ver,
                    str(old_dossier.get("model_used") or ""),
                    str(old_dossier.get("english_gloss") or ""),
                    str(old_dossier.get("transliteration") or ""),
                    str(old_dossier.get("category") or "other"),
                    str(old_dossier.get("summary") or ""),
                    str(old_dossier.get("etymology_and_variants") or ""),
                    str(old_dossier.get("confidence") or "medium"),
                    1 if old_dossier.get("is_mystery") else 0,
                    ev_str,
                    str(change_kind or "nuance_added"),
                    str(change_summary or ""),
                    str(old_dossier.get("updated_at") or old_dossier.get("created_at") or ""),
                ),
            )
        self._after_curation_write(revision_key=(domain, variant_key, next_ver))
        return next_ver

    def list_dossier_revisions(
        self,
        domain: str | None = None,
        variant_key: str | None = None,
        limit: int = 60,
    ) -> list[dict[str, Any]]:
        where = ["1=1"]
        params: list[Any] = []
        if domain:
            where.append("r.domain = ?")
            params.append(domain)
        if variant_key:
            where.append("r.variant_key = ?")
            params.append(variant_key)
        params.append(limit)
        rows = self.conn.execute(
            f"""
            SELECT r.*, c.cluster_id, c.canonical_form, c.dict_status, c.attestation_kind,
                   d.english_gloss AS current_gloss, d.category AS current_category,
                   d.summary AS current_summary, d.updated_at AS current_updated_at,
                   d.confidence AS current_confidence, d.is_mystery AS current_is_mystery,
                   d.model_used AS current_model_used, d.human_verified AS current_human_verified,
                   d.homograph_flag AS current_homograph_flag
            FROM dossier_revisions r
            LEFT JOIN clusters c ON c.domain = r.domain AND c.variant_key = r.variant_key
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE {' AND '.join(where)}
            ORDER BY r.archived_at DESC, r.version_num DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_mystery"] = bool(item.get("is_mystery"))
            item["current_is_mystery"] = bool(item.get("current_is_mystery"))
            item["current_human_verified"] = bool(item.get("current_human_verified"))
            item["current_homograph_flag"] = bool(item.get("current_homograph_flag"))
            try:
                item["evidence_snapshot"] = json.loads(item.get("evidence_json") or "{}")
            except Exception:
                item["evidence_snapshot"] = {}
            out.append(item)
        self._enrich_with_curation_tags(out)
        return out

    def get_last_session_snapshot(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT snapshot_id, payload_json, created_at FROM session_snapshots ORDER BY snapshot_id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        try:
            payload = json.loads(row["payload_json"])
        except Exception:
            payload = {}
        return {
            "snapshot_id": int(row["snapshot_id"]),
            "payload": payload,
            "created_at": str(row["created_at"]),
        }

    def select_clusters_for_auto_batch(
        self,
        mode: str = "unanalyzed",
        domain: str | None = "arabic_premodern",
        dict_status: str | None = "unattested",
        scope: str = "mysteries",
        target_model: str | None = None,
        only_different_model: bool = True,
        skip_human_verified: bool = True,
        exclude_near_known: bool = True,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Select clusters for full-auto research or cross-model cohort re-research."""
        where = ["1=1"]
        params: list[Any] = []
        if domain and domain not in ("all", "__all__"):
            where.append("c.domain = ?")
            params.append(domain)
        if exclude_near_known:
            where.append("c.near_known_flag = 0")

        if mode == "unanalyzed":
            where.append("(d.english_gloss IS NULL OR d.english_gloss = '')")
            if dict_status == "not_in_dicts":
                where.append("c.dict_status IN ('unattested', 'unrecorded_variant')")
            elif dict_status:
                where.append("c.dict_status = ?")
                params.append(dict_status)
        elif mode == "reanalyze_cohort":
            where.append("d.english_gloss IS NOT NULL AND d.english_gloss != ''")
            if scope == "mysteries":
                where.append("d.is_mystery = 1")
            elif scope == "unattested":
                where.append("c.dict_status = 'unattested'")
            elif scope == "unrecorded_variant":
                where.append("c.dict_status = 'unrecorded_variant'")
            elif scope == "not_in_dicts":
                where.append("c.dict_status IN ('unattested', 'unrecorded_variant')")
            elif scope == "low_confidence":
                where.append("LOWER(COALESCE(d.confidence, '')) IN ('low', 'medium')")
            elif scope == "strict_low_confidence":
                where.append("LOWER(COALESCE(d.confidence, '')) = 'low'")
            elif scope == "unverified":
                where.append("COALESCE(d.human_verified, 0) = 0")
            elif scope == "all_analyzed":
                pass
            else:
                raise ValueError(f"Unknown reanalyze scope: {scope}")
            if only_different_model and target_model:
                where.append("COALESCE(d.model_used, '') != ?")
                params.append(target_model)
            if skip_human_verified:
                where.append("COALESCE(d.human_verified, 0) = 0")
        else:
            raise ValueError(f"Unknown auto batch mode: {mode}")

        limit_sql = ""
        if limit is not None and int(limit) > 0:
            limit_sql = "LIMIT ?"
            params.append(int(limit))

        rows = self.conn.execute(
            f"""
            SELECT c.cluster_id, c.domain, c.canonical_form, c.variant_key,
                   c.doc_count, c.total_occurrences, c.dict_status,
                   d.model_used, d.confidence, d.is_mystery, d.transliteration, d.english_gloss
            FROM clusters c
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE {' AND '.join(where)}
            ORDER BY c.doc_count DESC, c.total_occurrences DESC, c.cluster_id ASC
            {limit_sql}
            """,
            params,
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_mystery"] = bool(item.get("is_mystery"))
            item["romanized"] = item.get("transliteration") or self._romanize_for_domain(
                str(item["domain"]), str(item["canonical_form"])
            )
            out.append(item)
        return out

    def save_session_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO session_snapshots (payload_json, created_at) VALUES (?, datetime('now'))",
                (json.dumps(payload, ensure_ascii=False),),
            )
            sid = int(cur.lastrowid)
        return {"snapshot_id": sid, "payload": payload}

    def save_passage_translation(
        self,
        domain: str,
        doc_id: str,
        seq_idx: int,
        english: str,
        model_used: str = "",
        notes: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a full manuscript passage translation keyed by stable (domain, doc_id, seq_idx)."""
        clean = english.strip()
        notes_str = json.dumps(notes or {}, ensure_ascii=False)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO passage_translations (domain, doc_id, seq_idx, english, model_used, notes_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(domain, doc_id, seq_idx) DO UPDATE SET
                    english = excluded.english,
                    model_used = excluded.model_used,
                    notes_json = excluded.notes_json,
                    updated_at = datetime('now')
                """,
                (domain, doc_id, int(seq_idx), clean, model_used, notes_str),
            )
        self._after_curation_write()
        return {
            "domain": domain,
            "doc_id": doc_id,
            "seq_idx": int(seq_idx),
            "english": clean,
            "model_used": model_used,
            "notes": notes or {},
        }

    def get_doc_passage_translations(self, domain: str, doc_id: str) -> dict[int, dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT seq_idx, english, model_used, notes_json, updated_at FROM passage_translations WHERE domain = ? AND doc_id = ?",
            (domain, doc_id),
        ).fetchall()
        out: dict[int, dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            try:
                d["notes"] = json.loads(d.pop("notes_json", "{}") or "{}")
            except Exception:
                d["notes"] = {}
            out[int(r["seq_idx"])] = d
        return out

    def get_passage_glossary_hints(
        self, passage_id: int, domain: str, max_hints: int = 15
    ) -> list[dict[str, Any]]:
        """Collect corpus knowledge (human-verified glosses, AI dossiers, dictionary glosses & explicit synonyms)
        for all rare clusters occurring inside a specific passage."""
        rows = self.conn.execute(
            """
            SELECT DISTINCT
                c.cluster_id, o.surface_form, c.canonical_form, c.variant_key,
                c.dict_status, c.dict_meta_json,
                d.english_gloss, d.transliteration, d.category, d.confidence,
                d.is_mystery, d.human_verified
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE o.passage_id = ? AND c.near_known_flag = 0
            """,
            (int(passage_id),),
        ).fetchall()
        if not rows:
            return []
        cids = [int(r["cluster_id"]) for r in rows]
        ph = ",".join("?" for _ in cids)
        syn_map: dict[int, list[str]] = {}
        for sr in self.conn.execute(
            f"SELECT cluster_id, language, foreign_form FROM explicit_synonyms WHERE cluster_id IN ({ph}) LIMIT 40",
            cids,
        ).fetchall():
            syn_map.setdefault(int(sr["cluster_id"]), []).append(f"{sr['language']}: {sr['foreign_form']}")

        hints: list[dict[str, Any]] = []
        seen_cids: set[int] = set()
        for r in rows:
            cid = int(r["cluster_id"])
            if cid in seen_cids:
                continue
            dm = json.loads(r["dict_meta_json"] or "{}")
            wikt = str(dm.get("wiktionary_gloss") or "").strip()
            dos_gloss = str(r["english_gloss"] or "").strip()
            syns = syn_map.get(cid, [])[:3]
            if not dos_gloss and not wikt and not syns:
                continue
            seen_cids.add(cid)
            if dos_gloss and r["human_verified"]:
                source = "human_verified"
                prio = 0
                gloss = dos_gloss
            elif dos_gloss:
                source = "ai_dossier"
                prio = 1
                gloss = dos_gloss
            elif wikt:
                source = "dictionary"
                prio = 2
                gloss = wikt
            else:
                source = "explicit_synonym"
                prio = 3
                gloss = "; ".join(syns)
            rom = str(r["transliteration"] or "") or self._romanize_for_domain(domain, r["canonical_form"])
            hints.append(
                {
                    "_prio": prio,
                    "cluster_id": cid,
                    "surface_form": r["surface_form"],
                    "canonical_form": r["canonical_form"],
                    "romanized": rom,
                    "gloss": gloss,
                    "category": r["category"] or "",
                    "confidence": r["confidence"] or "",
                    "is_mystery": bool(r["is_mystery"]),
                    "source": source,
                    "explicit_synonyms": syns,
                }
            )
        hints.sort(key=lambda x: (x["_prio"], x["romanized"]))
        for h in hints:
            h.pop("_prio", None)
        return hints[:max_hints]

    # ------------------------------------------------- scan sifter classifications
    def save_scan_classification(
        self,
        scan_id: str,
        verdict: str,
        source: str = "pgp_genizah",
        title: str = "",
        shelfmark: str = "",
        manifest_url: str = "",
        languages: str = "",
        orig_type: str = "",
        script_guess: str = "",
        ai_category: str = "",
        ai_summary: str = "",
        ai_model: str = "",
        note: str = "",
        queued_for_ocr: bool = False,
    ) -> dict[str, Any]:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO scan_classifications (
                    scan_id, source, title, shelfmark, manifest_url, languages, orig_type,
                    verdict, script_guess, ai_category, ai_summary, ai_model, note, queued_for_ocr, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(scan_id) DO UPDATE SET
                    verdict = excluded.verdict,
                    script_guess = CASE WHEN excluded.script_guess != '' THEN excluded.script_guess ELSE scan_classifications.script_guess END,
                    ai_category = CASE WHEN excluded.ai_category != '' THEN excluded.ai_category ELSE scan_classifications.ai_category END,
                    ai_summary = CASE WHEN excluded.ai_summary != '' THEN excluded.ai_summary ELSE scan_classifications.ai_summary END,
                    ai_model = CASE WHEN excluded.ai_model != '' THEN excluded.ai_model ELSE scan_classifications.ai_model END,
                    note = excluded.note,
                    queued_for_ocr = MAX(scan_classifications.queued_for_ocr, excluded.queued_for_ocr),
                    updated_at = datetime('now')
                """,
                (
                    scan_id, source, title, shelfmark, manifest_url, languages, orig_type,
                    verdict, script_guess, ai_category, ai_summary, ai_model, note.strip(),
                    1 if queued_for_ocr else 0,
                ),
            )
        self._after_curation_write()
        row = self.conn.execute("SELECT * FROM scan_classifications WHERE scan_id = ?", (scan_id,)).fetchone()
        return dict(row) if row else {"scan_id": scan_id, "verdict": verdict}

    def list_scan_classifications(self, verdict: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if verdict:
            rows = self.conn.execute(
                "SELECT * FROM scan_classifications WHERE verdict = ? ORDER BY updated_at DESC LIMIT ?",
                (verdict, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM scan_classifications ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["queued_for_ocr"] = bool(d.get("queued_for_ocr"))
            out.append(d)
        return out

    def get_scan_classification_stats(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT verdict, COUNT(*) AS n FROM scan_classifications GROUP BY verdict"
        ).fetchall()
        counts = {str(r["verdict"]): int(r["n"]) for r in rows}
        counts["total"] = sum(counts.values())
        return counts

    def save_procedure_curation(
        self,
        *,
        domain: str,
        proc_id: str,
        verdict: str,
        doc_id: str = "",
        seq_idx: int = 0,
        custom_category: str = "",
        title: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO procedure_curations
                    (domain, proc_id, doc_id, seq_idx, verdict, custom_category, title, note, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(domain, proc_id) DO UPDATE SET
                    doc_id = COALESCE(NULLIF(excluded.doc_id, ''), procedure_curations.doc_id),
                    seq_idx = CASE WHEN excluded.seq_idx > 0 THEN excluded.seq_idx ELSE procedure_curations.seq_idx END,
                    verdict = excluded.verdict,
                    custom_category = excluded.custom_category,
                    title = excluded.title,
                    note = excluded.note,
                    updated_at = datetime('now')
                """,
                (domain, proc_id, doc_id, int(seq_idx), verdict, custom_category, title, note),
            )
        self._after_curation_write()
        row = self.conn.execute(
            "SELECT * FROM procedure_curations WHERE domain = ? AND proc_id = ?",
            (domain, proc_id),
        ).fetchone()
        return dict(row) if row else {}

    def list_procedure_curations(self, domain: str) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM procedure_curations WHERE domain = ?", (domain,)
        ).fetchall()
        return {str(r["proc_id"]): dict(r) for r in rows}

    def get_procedure_curation_stats(self, domain: str) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT verdict, COUNT(*) AS n FROM procedure_curations WHERE domain = ? GROUP BY verdict",
            (domain,),
        ).fetchall()
        counts = {str(r["verdict"]): int(r["n"]) for r in rows}
        counts["total"] = sum(counts.values())
        return counts

    def save_extracted_procedures(
        self,
        *,
        domain: str,
        doc_id: str,
        seq_idx: int,
        passage_id: int | None,
        model_used: str,
        procedures: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Persist LLM-extracted structured recipes/procedures/treatments for a passage."""
        with self.conn:
            self.conn.execute(
                "DELETE FROM extracted_procedures WHERE domain = ? AND doc_id = ? AND seq_idx = ?",
                (domain, doc_id, int(seq_idx)),
            )
            for idx, proc in enumerate(procedures):
                self.conn.execute(
                    """
                    INSERT INTO extracted_procedures (
                        domain, doc_id, seq_idx, proc_idx, passage_id,
                        title, original_name, category, preparation_type,
                        confidence, model_used, payload_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                    """,
                    (
                        domain,
                        doc_id,
                        int(seq_idx),
                        idx,
                        int(passage_id) if passage_id is not None else None,
                        str(proc.get("title") or "Historical Procedure").strip(),
                        str(proc.get("original_name") or "").strip(),
                        str(proc.get("category") or "medical_treatment").strip(),
                        str(proc.get("preparation_type") or "other").strip(),
                        str(proc.get("confidence") or "medium").strip().lower(),
                        str(model_used or ""),
                        json.dumps(proc, ensure_ascii=False),
                    ),
                )
        self._after_curation_write(table="extracted_procedures")
        return self.get_extracted_procedures_for_passage(domain=domain, doc_id=doc_id, seq_idx=seq_idx)

    def get_extracted_procedures_for_passage(
        self, domain: str, doc_id: str, seq_idx: int
    ) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT ep.*, d.title AS doc_title, d.date_ah, d.date_ce, d.region, d.discipline
            FROM extracted_procedures ep
            LEFT JOIN documents d ON d.doc_id = ep.doc_id
            WHERE ep.domain = ? AND ep.doc_id = ? AND ep.seq_idx = ?
            ORDER BY ep.proc_idx ASC
            """,
            (domain, doc_id, int(seq_idx)),
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            try:
                item["data"] = json.loads(item.pop("payload_json", "{}"))
            except Exception:
                item["data"] = {}
            out.append(item)
        return out

    def list_extracted_procedures(
        self,
        domain: str | None = None,
        doc_id: str | None = None,
        category: str | None = None,
        q: str = "",
        limit: int = 80,
    ) -> dict[str, Any]:
        where = ["1=1"]
        params: list[Any] = []
        if domain and domain not in ("all", "__all__"):
            where.append("ep.domain = ?")
            params.append(domain)
        if doc_id:
            where.append("ep.doc_id = ?")
            params.append(doc_id)
        if category:
            where.append("ep.category = ?")
            params.append(category)
        ql = q.strip()
        if ql:
            where.append(
                "(ep.title LIKE ? OR ep.original_name LIKE ? OR ep.payload_json LIKE ? OR ep.doc_id LIKE ?)"
            )
            like = f"%{ql}%"
            params.extend([like, like, like, like])

        cat_rows = self.conn.execute(
            f"SELECT ep.category, COUNT(*) AS n FROM extracted_procedures ep WHERE {' AND '.join(where[:1] + ([where[1]] if (domain and domain not in ('all', '__all__')) else []))} GROUP BY ep.category",
            params[:1] if (domain and domain not in ("all", "__all__")) else [],
        ).fetchall()
        cat_counts = {str(r["category"]): int(r["n"]) for r in cat_rows}
        total = int(
            self.conn.execute(
                f"SELECT COUNT(*) FROM extracted_procedures ep WHERE {' AND '.join(where)}",
                params,
            ).fetchone()[0]
        )
        rows = self.conn.execute(
            f"""
            SELECT ep.*, d.title AS doc_title, d.date_ah, d.date_ce, d.region, d.discipline
            FROM extracted_procedures ep
            LEFT JOIN documents d ON d.doc_id = ep.doc_id
            WHERE {' AND '.join(where)}
            ORDER BY ep.updated_at DESC, ep.doc_id ASC, ep.seq_idx ASC, ep.proc_idx ASC
            LIMIT ?
            """,
            [*params, limit],
        ).fetchall()
        items = []
        for r in rows:
            item = dict(r)
            try:
                item["data"] = json.loads(item.pop("payload_json", "{}"))
            except Exception:
                item["data"] = {}
            items.append(item)
        return {
            "total": total,
            "category_counts": cat_counts,
            "items": items,
        }

    def delete_extracted_procedure(self, domain: str, doc_id: str, seq_idx: int, proc_idx: int) -> bool:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM extracted_procedures WHERE domain = ? AND doc_id = ? AND seq_idx = ? AND proc_idx = ?",
                (domain, doc_id, int(seq_idx), int(proc_idx)),
            )
        return cur.rowcount > 0

    def get_triage_metrics(self, domain: str = "arabic_premodern") -> dict[str, Any]:
        rows = self.conn.execute(
            "SELECT verdict, COUNT(*) AS n FROM triage_reviews WHERE domain = ? GROUP BY verdict",
            (domain,),
        ).fetchall()
        counts = {r["verdict"]: int(r["n"]) for r in rows}
        total = sum(counts.values())
        real = counts.get("real_discovery", 0)
        known = counts.get("known_term", 0)
        noise = counts.get("ocr_noise", 0)
        homog = counts.get("homograph", 0)
        precision_signal = round(100.0 * (real + known) / max(1, total), 1) if total else 0.0
        noise_rate = round(100.0 * noise / max(1, total), 1) if total else 0.0
        verified_dossiers = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM dossiers d JOIN clusters c ON c.cluster_id = d.cluster_id "
                "WHERE c.domain = ? AND d.human_verified = 1",
                (domain,),
            ).fetchone()[0]
        )
        return {
            "domain": domain,
            "total_reviewed": total,
            "verdicts": counts,
            "signal_precision_pct": precision_signal,
            "ocr_noise_rate_pct": noise_rate,
            "homographs_confirmed": homog,
            "human_verified_dossiers": verified_dossiers,
        }

    def get_triage_queue(self, domain: str = "arabic_premodern", limit: int = 20) -> list[dict[str, Any]]:
        """Return prioritized unreviewed clusters (unattested / mysteries / unrecorded variants) for rapid triage."""
        rows = self.conn.execute(
            """
            SELECT c.*, d.english_gloss, d.transliteration, d.category, d.summary, d.is_mystery,
                   d.confidence, d.human_verified
            FROM clusters c
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE c.domain = ? AND c.near_known_flag = 0
              AND NOT EXISTS (
                  SELECT 1 FROM triage_reviews tr
                  WHERE tr.domain = c.domain AND tr.variant_key = c.variant_key
              )
            ORDER BY
              CASE WHEN c.dict_status = 'unattested' THEN 0
                   WHEN c.dict_status = 'unrecorded_variant' THEN 1
                   WHEN d.is_mystery = 1 THEN 2
                   ELSE 3 END ASC,
              CASE WHEN d.english_gloss IS NOT NULL AND d.english_gloss != '' THEN 0 ELSE 1 END ASC,
              c.doc_count DESC
            LIMIT ?
            """,
            (domain, limit),
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["variant_forms"] = json.loads(item["variant_forms_json"])
            item["dict_meta"] = json.loads(item.get("dict_meta_json") or "{}")
            item["romanized"] = item.get("transliteration") or self._romanize_for_domain(domain, item["canonical_form"])
            item["human_verified"] = bool(item.get("human_verified"))
            samples = self.cluster_samples(int(item["cluster_id"]), per_doc=1, max_docs=2)
            item["sample_snippets"] = [
                {
                    "doc_id": s["doc_id"],
                    "date_ah": s.get("date_ah"),
                    "surface_form": s["surface_form"],
                    "snippet": f"{s['context_before'][-70:]} 【{s['surface_form']}】 {s['context_after'][:70]}".strip(),
                }
                for s in samples
            ]
            out.append(item)
        return out

    def snapshot_dossiers(self, domain: str) -> dict[str, dict[str, Any]]:
        """Snapshot existing LLM dossiers keyed by variant_key so corpus rebuilds never lose them."""
        rows = self.conn.execute(
            """
            SELECT c.variant_key, d.*
            FROM dossiers d
            JOIN clusters c ON c.cluster_id = d.cluster_id
            WHERE c.domain = ?
            """,
            (domain,),
        ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            item = dict(r)
            vkey = item.pop("variant_key")
            out[vkey] = item
        return out

    def restore_dossiers(self, domain: str, snapshot: dict[str, dict[str, Any]]) -> int:
        """Re-attach snapshotted dossiers onto newly created cluster_ids matching variant_key."""
        if not snapshot:
            return 0
        restored = 0
        rows = self.conn.execute(
            "SELECT cluster_id, variant_key FROM clusters WHERE domain = ?", (domain,)
        ).fetchall()
        with self.conn:
            for r in rows:
                old = snapshot.get(r["variant_key"])
                if not old:
                    continue
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO dossiers (
                        cluster_id, model_used, english_gloss, transliteration, category,
                        summary, etymology_and_variants, confidence, is_mystery,
                        semantic_min_sim, semantic_mean_sim, homograph_flag,
                        passage_translations_json, raw_json, created_at,
                        human_verified, curator_note, evidence_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(r["cluster_id"]),
                        old["model_used"],
                        old["english_gloss"],
                        old["transliteration"],
                        old["category"],
                        old["summary"],
                        old["etymology_and_variants"],
                        old["confidence"],
                        old["is_mystery"],
                        old["semantic_min_sim"],
                        old["semantic_mean_sim"],
                        old["homograph_flag"],
                        old["passage_translations_json"],
                        old["raw_json"],
                        old["created_at"],
                        int(old.get("human_verified") or 0),
                        str(old.get("curator_note") or ""),
                        str(old.get("evidence_json") or "{}"),
                        str(old.get("updated_at") or ""),
                    ),
                )
                restored += 1
        return restored

    def clear_domain(self, domain: str) -> None:
        # Delete child tables explicitly in dependency order with foreign-key cascade scans disabled
        # (avoids O(clusters * cluster_edges) unindexed FK scans on large multi-domain databases).
        self.conn.execute("PRAGMA foreign_keys = OFF")
        try:
            with self.conn:
                self.conn.execute("DELETE FROM cluster_edges WHERE domain = ?", (domain,))
                self.conn.execute("DELETE FROM doc_edges WHERE domain = ?", (domain,))
                self.conn.execute(
                    "DELETE FROM dossiers WHERE cluster_id IN (SELECT cluster_id FROM clusters WHERE domain = ?)",
                    (domain,),
                )
                self.conn.execute(
                    "DELETE FROM occurrences WHERE doc_id IN (SELECT doc_id FROM documents WHERE domain = ?)",
                    (domain,),
                )
                self.conn.execute("DELETE FROM clusters WHERE domain = ?", (domain,))
                self.conn.execute(
                    "DELETE FROM passages WHERE doc_id IN (SELECT doc_id FROM documents WHERE domain = ?)",
                    (domain,),
                )
                self.conn.execute("DELETE FROM documents WHERE domain = ?", (domain,))
        finally:
            self.conn.execute("PRAGMA foreign_keys = ON")

    def clear_clusters(self, domain: str) -> None:
        self.conn.execute("PRAGMA foreign_keys = OFF")
        try:
            with self.conn:
                self.conn.execute("DELETE FROM cluster_edges WHERE domain = ?", (domain,))
                self.conn.execute("DELETE FROM doc_edges WHERE domain = ?", (domain,))
                self.conn.execute(
                    "DELETE FROM dossiers WHERE cluster_id IN (SELECT cluster_id FROM clusters WHERE domain = ?)",
                    (domain,),
                )
                self.conn.execute(
                    "DELETE FROM occurrences WHERE cluster_id IN (SELECT cluster_id FROM clusters WHERE domain = ?)",
                    (domain,),
                )
                self.conn.execute("DELETE FROM clusters WHERE domain = ?", (domain,))
        finally:
            self.conn.execute("PRAGMA foreign_keys = ON")

    def clear_network(self, domain: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM cluster_edges WHERE domain = ?", (domain,))
            self.conn.execute("DELETE FROM doc_edges WHERE domain = ?", (domain,))
            self.conn.execute("UPDATE documents SET community_id = NULL WHERE domain = ?", (domain,))
            self.conn.execute("UPDATE clusters SET community_id = NULL WHERE domain = ?", (domain,))

    def upsert_document(
        self, doc: DocumentRecord, passages: list[PassageRecord]
    ) -> dict[int, int]:
        if doc.date_ah is None:
            date_ce = None
        elif doc.domain == "arabic_premodern":
            date_ce = int(round(622 + doc.date_ah * 0.9702)) if doc.date_ah > 0 else None
        else:
            date_ce = doc.date_ah
        disc = str((doc.metadata or {}).get("discipline") or "").strip() or infer_document_discipline(
            doc_id=doc.doc_id,
            title=doc.title,
            author=doc.author,
            genre=doc.genre,
            source_type=doc.source_type,
            domain=doc.domain,
        )
        with self.conn:
            self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))
            self.conn.execute(
                """
                INSERT INTO documents (
                    doc_id, uri, title, author, date_ah, region, genre,
                    domain, source_type, discipline, token_count, metadata_json, date_ce
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_id,
                    doc.uri,
                    doc.title,
                    doc.author,
                    doc.date_ah,
                    doc.region,
                    doc.genre,
                    doc.domain,
                    doc.source_type,
                    disc,
                    doc.token_count,
                    json.dumps(doc.metadata, ensure_ascii=False),
                    date_ce,
                ),
            )
            seq_to_id: dict[int, int] = {}
            cur = self.conn.cursor()
            for p in passages:
                cur.execute(
                    """
                    INSERT INTO passages (doc_id, seq_idx, heading, page_ref, raw_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (doc.doc_id, p.seq_idx, p.heading, p.page_ref, p.raw_text),
                )
                seq_to_id[p.seq_idx] = int(cur.lastrowid)
            return seq_to_id

    def insert_clusters_and_occurrences(
        self,
        clusters: list[ClusterRecord],
        occurrences_by_key: dict[str, list[OccurrenceRecord]],
        passage_id_map: dict[tuple[str, int], int],
    ) -> None:
        with self.conn:
            cur = self.conn.cursor()
            for c in clusters:
                cur.execute(
                    """
                    INSERT INTO clusters (
                        domain, variant_key, canonical_form, variant_forms_json,
                        doc_count, total_occurrences, idf_score,
                        near_known_flag, near_known_match,
                        max_context_sim, mean_context_sim, attestation_kind, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.domain,
                        c.variant_key,
                        c.canonical_form,
                        json.dumps(c.variant_forms, ensure_ascii=False),
                        c.doc_count,
                        c.total_occurrences,
                        c.idf_score,
                        1 if c.near_known_flag else 0,
                        c.near_known_match,
                        c.max_context_sim,
                        c.mean_context_sim,
                        c.attestation_kind,
                        c.status,
                    ),
                )
                cluster_id = int(cur.lastrowid)
                occs = occurrences_by_key.get(c.variant_key, [])
                cur.executemany(
                    """
                    INSERT INTO occurrences (
                        cluster_id, doc_id, passage_id, surface_form, normalized_form,
                        char_start, char_end, context_before, context_after, bbox_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            cluster_id,
                            o.doc_id,
                            passage_id_map[(o.doc_id, o.passage_seq)],
                            o.surface_form,
                            o.normalized_form,
                            o.char_start,
                            o.char_end,
                            o.context_before,
                            o.context_after,
                            json.dumps(o.bbox, ensure_ascii=False) if o.bbox else None,
                        )
                        for o in occs
                    ],
                )

    def save_network(
        self,
        domain: str,
        doc_edges: list[dict[str, Any]],
        cluster_edges: list[dict[str, Any]],
        doc_communities: dict[str, int],
        cluster_communities: dict[int, int],
    ) -> None:
        self.clear_network(domain)
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO doc_edges (
                    domain, src_doc_id, dst_doc_id, weight, shared_cluster_count,
                    independent_shared, reuse_shared, edge_type, top_terms_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        domain,
                        e["src_doc_id"],
                        e["dst_doc_id"],
                        e["weight"],
                        e["shared_cluster_count"],
                        e["independent_shared"],
                        e["reuse_shared"],
                        e["edge_type"],
                        json.dumps(e["top_terms"], ensure_ascii=False),
                    )
                    for e in doc_edges
                ],
            )
            self.conn.executemany(
                """
                INSERT INTO cluster_edges (
                    domain, src_cluster_id, dst_cluster_id, weight, co_passage_count, co_doc_count
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        domain,
                        e["src_cluster_id"],
                        e["dst_cluster_id"],
                        e["weight"],
                        e["co_passage_count"],
                        e["co_doc_count"],
                    )
                    for e in cluster_edges
                ],
            )
            self.conn.executemany(
                "UPDATE documents SET community_id = ? WHERE doc_id = ? AND domain = ?",
                [(cid, doc_id, domain) for doc_id, cid in doc_communities.items()],
            )
            self.conn.executemany(
                "UPDATE clusters SET community_id = ? WHERE cluster_id = ? AND domain = ?",
                [(comm_id, cl_id, domain) for cl_id, comm_id in cluster_communities.items()],
            )

    def summary_stats(self, domain: str = "arabic_premodern") -> dict[str, Any]:
        doc_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS n_docs,
                COALESCE(SUM(token_count), 0) AS n_tokens,
                COUNT(DISTINCT community_id) AS n_doc_communities
            FROM documents WHERE domain = ?
            """,
            (domain,),
        ).fetchone()
        pass_row = self.conn.execute(
            """
            SELECT COUNT(*) AS n_passages
            FROM passages p JOIN documents d ON d.doc_id = p.doc_id
            WHERE d.domain = ?
            """,
            (domain,),
        ).fetchone()
        cl_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS n_clusters,
                COALESCE(SUM(CASE WHEN near_known_flag = 0 THEN 1 ELSE 0 END), 0) AS n_clean_clusters,
                COALESCE(SUM(CASE WHEN attestation_kind = 'independent' AND near_known_flag = 0 THEN 1 ELSE 0 END), 0) AS n_independent_clean,
                COALESCE(SUM(CASE WHEN attestation_kind = 'verbatim_reuse' THEN 1 ELSE 0 END), 0) AS n_verbatim_reuse,
                COUNT(DISTINCT CASE WHEN near_known_flag = 0 THEN community_id END) AS n_guild_communities
            FROM clusters
            WHERE domain = ?
            """,
            (domain,),
        ).fetchone()
        occ_row = self.conn.execute(
            """
            SELECT COUNT(*) AS n_occs
            FROM occurrences o JOIN clusters c ON c.cluster_id = o.cluster_id
            WHERE c.domain = ?
            """,
            (domain,),
        ).fetchone()
        de_row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM doc_edges WHERE domain = ?", (domain,)
        ).fetchone()
        ce_row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM cluster_edges WHERE domain = ?", (domain,)
        ).fetchone()
        dos_row = self.conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM dossiers d JOIN clusters c ON c.cluster_id = d.cluster_id
            WHERE c.domain = ?
            """,
            (domain,),
        ).fetchone()
        return {
            "documents": int(doc_row["n_docs"]),
            "tokens": int(doc_row["n_tokens"]),
            "passages": int(pass_row["n_passages"]),
            "clusters_total": int(cl_row["n_clusters"]),
            "clusters_clean": int(cl_row["n_clean_clusters"]),
            "clusters_independent_clean": int(cl_row["n_independent_clean"]),
            "clusters_verbatim_reuse": int(cl_row["n_verbatim_reuse"]),
            "occurrences": int(occ_row["n_occs"]),
            "doc_edges": int(de_row["n"]),
            "doc_communities": int(doc_row["n_doc_communities"]),
            "guild_edges": int(ce_row["n"]),
            "guild_communities": int(cl_row["n_guild_communities"]),
            "dossiers": int(dos_row["n"]),
        }

    def save_occurrence_translation(self, cluster_id: int, occ_id: int, english: str) -> list[dict[str, Any]]:
        """Persist a single manually-translated snippet so it survives refreshes and re-analyses."""
        clean = english.strip()
        if not clean:
            return []
        existing = self.get_dossier(cluster_id)
        merged_map: dict[int, str] = {}
        if existing:
            for pt in existing.get("passage_translations", []):
                if isinstance(pt, dict) and "occ_id" in pt and str(pt.get("english") or "").strip():
                    merged_map[int(pt["occ_id"])] = str(pt["english"]).strip()
        merged_map[int(occ_id)] = clean
        merged_list = [{"occ_id": k, "english": v} for k, v in merged_map.items()]
        pt_json = json.dumps(merged_list, ensure_ascii=False)
        with self.conn:
            if existing:
                self.conn.execute(
                    "UPDATE dossiers SET passage_translations_json = ?, updated_at = datetime('now') WHERE cluster_id = ?",
                    (pt_json, int(cluster_id)),
                )
            else:
                self.conn.execute(
                    """
                    INSERT INTO dossiers (
                        cluster_id, model_used, passage_translations_json, created_at, updated_at
                    ) VALUES (?, 'snippet-translate', ?, datetime('now'), datetime('now'))
                    """,
                    (int(cluster_id), pt_json),
                )
        self._after_curation_write(dossier_cluster_id=int(cluster_id))
        return merged_list

    def upsert_dossier(self, dossier: dict[str, Any]) -> None:
        ev_raw = dossier.get("evidence_json")
        if not isinstance(ev_raw, str):
            ev_raw = json.dumps(dossier.get("evidence_snapshot") or {}, ensure_ascii=False)
        # Defensive merge: never drop previously saved/manual snippet translations on re-analysis!
        merged_map: dict[int, str] = {}
        existing = self.get_dossier(int(dossier["cluster_id"]))
        if existing:
            for pt in existing.get("passage_translations", []):
                if isinstance(pt, dict) and "occ_id" in pt and str(pt.get("english") or "").strip():
                    merged_map[int(pt["occ_id"])] = str(pt["english"]).strip()
        for pt in dossier.get("passage_translations", []) or []:
            if isinstance(pt, dict) and "occ_id" in pt and str(pt.get("english") or "").strip():
                merged_map[int(pt["occ_id"])] = str(pt["english"]).strip()
        merged_trans = [{"occ_id": k, "english": v} for k, v in merged_map.items()]
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO dossiers (
                    cluster_id, model_used, english_gloss, transliteration, category,
                    summary, etymology_and_variants, confidence, is_mystery,
                    passage_translations_json, raw_json, evidence_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                ON CONFLICT(cluster_id) DO UPDATE SET
                    model_used = excluded.model_used,
                    english_gloss = excluded.english_gloss,
                    transliteration = excluded.transliteration,
                    category = excluded.category,
                    summary = excluded.summary,
                    etymology_and_variants = excluded.etymology_and_variants,
                    confidence = excluded.confidence,
                    is_mystery = excluded.is_mystery,
                    passage_translations_json = excluded.passage_translations_json,
                    raw_json = excluded.raw_json,
                    evidence_json = excluded.evidence_json,
                    updated_at = datetime('now')
                """,
                (
                    int(dossier["cluster_id"]),
                    str(dossier.get("model_used", "")),
                    str(dossier.get("english_gloss", "")),
                    str(dossier.get("transliteration", "")),
                    str(dossier.get("category", "other")),
                    str(dossier.get("summary", "")),
                    str(dossier.get("etymology_and_variants", "")),
                    str(dossier.get("confidence", "medium")),
                    1 if dossier.get("is_mystery") else 0,
                    json.dumps(merged_trans, ensure_ascii=False),
                    json.dumps(dossier.get("raw_json", {}), ensure_ascii=False),
                    ev_raw,
                ),
            )
        self._after_curation_write(dossier_cluster_id=int(dossier["cluster_id"]))

    def update_cluster_semantics(
        self,
        cluster_id: int,
        semantic_min_sim: float,
        semantic_mean_sim: float,
        homograph_flag: bool,
    ) -> None:
        with self.conn:
            cur = self.conn.execute(
                """
                UPDATE dossiers
                SET semantic_min_sim = ?, semantic_mean_sim = ?, homograph_flag = ?
                WHERE cluster_id = ?
                """,
                (semantic_min_sim, semantic_mean_sim, 1 if homograph_flag else 0, cluster_id),
            )
            if cur.rowcount == 0:
                self.conn.execute(
                    """
                    INSERT INTO dossiers (
                        cluster_id, model_used, semantic_min_sim, semantic_mean_sim, homograph_flag
                    ) VALUES (?, 'embeddings-only', ?, ?, ?)
                    """,
                    (cluster_id, semantic_min_sim, semantic_mean_sim, 1 if homograph_flag else 0),
                )

    def get_dossier(self, cluster_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM dossiers WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["is_mystery"] = bool(d.get("is_mystery"))
        d["homograph_flag"] = bool(d.get("homograph_flag"))
        d["passage_translations"] = json.loads(d.pop("passage_translations_json", "[]"))
        d["raw_json"] = json.loads(d.get("raw_json", "{}"))
        try:
            d["evidence_snapshot"] = json.loads(d.get("evidence_json") or "{}")
        except Exception:
            d["evidence_snapshot"] = {}
        return d

    def _romanize_for_domain(self, domain: str, text: str) -> str:
        if domain == "arabic_premodern":
            return romanize_arabic(text)
        if domain == "greek_ancient":
            return romanize_greek(text)
        if domain.startswith("custom_"):
            if any("\u0600" <= ch <= "\u06FF" for ch in text):
                return romanize_arabic(text)
            if any("\u0370" <= ch <= "\u03FF" or "\u1F00" <= ch <= "\u1FFF" for ch in text):
                return romanize_greek(text)
        return text

    def top_clusters(
        self,
        domain: str = "arabic_premodern",
        limit: int = 50,
        exclude_near_known: bool = True,
        attestation_kind: str | None = None,
        min_variants: int = 1,
        min_docs: int | None = None,
        max_docs: int | None = None,
        search: str | None = None,
        category: str | None = None,
        mysteries_only: bool = False,
        homographs_only: bool = False,
        analyzed_only: bool = False,
        unanalyzed_only: bool = False,
        source_type: str | None = None,
        discipline: str | None = None,
        dict_status: str | None = None,
        hide_seen: bool = False,
    ) -> list[dict[str, Any]]:
        where = ["c.domain = ?"]
        params: list[Any] = [domain]
        if exclude_near_known:
            where.append("c.near_known_flag = 0")
        if attestation_kind:
            where.append("c.attestation_kind = ?")
            params.append(attestation_kind)
        if min_docs is not None:
            where.append("c.doc_count >= ?")
            params.append(min_docs)
        if max_docs is not None:
            where.append("c.doc_count <= ?")
            params.append(max_docs)
        if category:
            where.append("d.category = ?")
            params.append(category)
        if mysteries_only:
            where.append("d.is_mystery = 1")
        if homographs_only:
            where.append("d.homograph_flag = 1")
        if analyzed_only:
            where.append("d.english_gloss IS NOT NULL AND d.english_gloss != ''")
        if unanalyzed_only:
            where.append("(d.english_gloss IS NULL OR d.english_gloss = '')")
        if dict_status:
            if dict_status == "not_in_dicts":
                where.append("c.dict_status IN ('unattested', 'unrecorded_variant')")
            else:
                where.append("c.dict_status = ?")
                params.append(dict_status)
        if source_type:
            where.append(
                "EXISTS (SELECT 1 FROM occurrences o2 JOIN documents doc2 ON doc2.doc_id = o2.doc_id "
                "WHERE o2.cluster_id = c.cluster_id AND doc2.source_type = ?)"
            )
            params.append(source_type)
        if discipline:
            if discipline == "cross_discipline":
                where.append(
                    "(SELECT COUNT(DISTINCT doc3.discipline) FROM occurrences o3 JOIN documents doc3 ON doc3.doc_id = o3.doc_id "
                    "WHERE o3.cluster_id = c.cluster_id AND doc3.discipline != '') >= 2"
                )
            else:
                where.append(
                    "EXISTS (SELECT 1 FROM occurrences o3 JOIN documents doc3 ON doc3.doc_id = o3.doc_id "
                    "WHERE o3.cluster_id = c.cluster_id AND doc3.discipline = ?)"
                )
                params.append(discipline)
        if hide_seen:
            where.append(
                "NOT EXISTS (SELECT 1 FROM activity_log al WHERE al.domain = c.domain AND al.variant_key = c.variant_key)"
            )
        if search:
            where.append(
                "(c.canonical_form LIKE ? OR c.variant_key LIKE ? OR c.variant_forms_json LIKE ? "
                "OR COALESCE(d.english_gloss, '') LIKE ? OR COALESCE(d.transliteration, '') LIKE ? "
                "OR COALESCE(c.dict_meta_json, '') LIKE ? OR COALESCE(cn.note, '') LIKE ?)"
            )
            like = f"%{search}%"
            params.extend([like, like, like, like, like, like, like])

        order_by = (
            "c.total_occurrences DESC, c.doc_count DESC"
            if max_docs is not None
            else "c.doc_count DESC, c.total_occurrences DESC"
        )
        sql = f"""
            SELECT
                c.*,
                d.model_used,
                d.english_gloss,
                d.transliteration,
                d.category,
                d.confidence,
                d.is_mystery,
                d.homograph_flag,
                d.human_verified,
                d.curator_note,
                d.created_at AS dossier_created_at,
                d.updated_at AS dossier_updated_at,
                cn.note AS user_note
            FROM clusters c
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            LEFT JOIN cluster_notes cn ON cn.domain = c.domain AND cn.variant_key = c.variant_key
            WHERE {' AND '.join(where)}
            ORDER BY {order_by}
            LIMIT ?
        """
        params.append(limit * 4 if min_variants > 1 else limit)
        rows = self.conn.execute(sql, params).fetchall()
        seen_map = self.get_seen_map(domain)
        results: list[dict[str, Any]] = []
        for r in rows:
            variants = json.loads(r["variant_forms_json"])
            if len(variants) < min_variants:
                continue
            item = dict(r)
            item["variant_forms"] = variants
            item["dict_meta"] = json.loads(item.get("dict_meta_json") or "{}")
            item["last_seen_at"] = seen_map.get(str(item["variant_key"]), "")
            item["romanized"] = item.get("transliteration") or self._romanize_for_domain(
                domain, item["canonical_form"]
            )
            results.append(item)
            if len(results) >= limit:
                break
        return results

    def cluster_detail(self, cluster_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM clusters WHERE cluster_id = ?", (cluster_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        domain = item["domain"]
        item["variant_forms"] = json.loads(item["variant_forms_json"])
        item["dict_meta"] = json.loads(item.get("dict_meta_json") or "{}")
        item["variant_forms_romanized"] = {
            k: self._romanize_for_domain(domain, k) for k in item["variant_forms"]
        }
        dossier = self.get_dossier(cluster_id)
        item["dossier"] = dossier
        item["romanized"] = (
            (dossier.get("transliteration") if dossier else "")
            or self._romanize_for_domain(domain, item["canonical_form"])
        )

        # Per-document summary for timeline / regional spread
        doc_rows = self.conn.execute(
            """
            SELECT
                d.doc_id, d.title, d.author, d.date_ah, d.region, d.community_id,
                d.source_type, d.discipline, d.metadata_json,
                COUNT(*) AS stored_occs
            FROM occurrences o
            JOIN documents d ON d.doc_id = o.doc_id
            WHERE o.cluster_id = ?
            GROUP BY d.doc_id
            ORDER BY d.date_ah ASC NULLS LAST, d.doc_id
            """,
            (cluster_id,),
        ).fetchall()
        docs_out: list[dict[str, Any]] = []
        iiif_by_doc: dict[str, str] = {}
        for r in doc_rows:
            dd = dict(r)
            meta = json.loads(dd.pop("metadata_json", "{}") or "{}")
            iurl = str(meta.get("IIIF") or meta.get("iiif_url") or "").strip()
            dd["iiif_url"] = iurl
            if iurl:
                iiif_by_doc[dd["doc_id"]] = iurl
            docs_out.append(dd)
        item["documents"] = docs_out
        item["disciplines"] = sorted({str(dd.get("discipline") or "") for dd in docs_out if dd.get("discipline")})

        # Sample occurrences across docs + attach cached English translations & cross-links
        trans_map = {}
        if dossier:
            for pt in dossier.get("passage_translations", []):
                if isinstance(pt, dict) and "occ_id" in pt:
                    trans_map[int(pt["occ_id"])] = str(pt.get("english", ""))
        occs = self.cluster_samples(cluster_id, per_doc=3, max_docs=30)
        passage_ids = sorted({int(o["passage_id"]) for o in occs if o.get("passage_id")})
        crosslink_terms, by_passage = self.get_passage_crosslinks(
            passage_ids=passage_ids,
            domain=domain,
            exclude_cluster_id=cluster_id,
        )
        # Also include analyzed dossiers in this domain so cross-links work across translations
        analyzed_terms = self.get_analyzed_tooltip_terms(domain=domain, exclude_cluster_id=cluster_id)
        for tid, tmeta in analyzed_terms.items():
            crosslink_terms.setdefault(tid, tmeta)

        flags_map = self.get_ocr_flags_map(domain=domain)
        item["cluster_flag"] = flags_map.get(("cluster", item["variant_key"]))

        for o in occs:
            en_trans = trans_map.get(int(o["occ_id"]), "")
            o["english_translation"] = en_trans
            o["iiif_url"] = iiif_by_doc.get(o["doc_id"], "")
            p_entries = by_passage.get(int(o["passage_id"]), [])

            # Automatic broken-OCR detection + persistent user flag
            visible_full = f"{o['context_before']} {o['surface_form']} {o['context_after']}"
            q = score_ocr_noise(visible_full, domain=domain)
            pkey = f"{o['doc_id']}:{o.get('seq_idx', o['passage_id'])}"
            o["passage_key"] = pkey
            o["ocr_suspect"] = q["is_suspect"]
            o["ocr_noise_score"] = q["noise_score"]
            o["ocr_reasons"] = q["reasons"]
            o["user_flag"] = flags_map.get(("passage", pkey))

            # Arabic surface links present in the visible snippet
            visible_ar = f"{o['context_before']} {o['context_after']}"
            ar_links: list[dict[str, Any]] = []
            seen_ar: set[tuple[str, int]] = set()
            for ent in p_entries:
                surf = ent["surface_form"]
                cid_other = int(ent["cluster_id"])
                if surf and surf in visible_ar and (surf, cid_other) not in seen_ar:
                    seen_ar.add((surf, cid_other))
                    ar_links.append({"surface_form": surf, "cluster_id": cid_other})
            o["arabic_links"] = ar_links

            # English translation cross-links (passage co-occurring clusters get fuzzy phonetic matching;
            # global analyzed dossiers outside the passage require exact folded/transliterated matches!)
            if en_trans:
                p_cids = {int(ent["cluster_id"]) for ent in p_entries}
                cand_list = [{**crosslink_terms[c], "_in_passage": True} for c in p_cids if c in crosslink_terms]
                cand_list += [
                    {**t, "_in_passage": False} for tid, t in analyzed_terms.items() if tid not in p_cids
                ]
                o["english_links"] = find_english_crosslinks(
                    en_trans, cand_list, exclude_cluster_id=cluster_id
                )
            else:
                o["english_links"] = []

        item["occurrences"] = occs
        item["crosslink_terms"] = {str(k): v for k, v in crosslink_terms.items()}

        # Co-occurring guild neighbors (with romanization + cached English gloss & summary for tooltips)
        neighbor_rows = self.conn.execute(
            """
            SELECT
                CASE WHEN ce.src_cluster_id = ? THEN ce.dst_cluster_id ELSE ce.src_cluster_id END AS neighbor_id,
                c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences, c.community_id, c.attestation_kind,
                d.english_gloss, d.transliteration, d.category, d.summary, d.is_mystery,
                ce.weight, ce.co_passage_count, ce.co_doc_count
            FROM cluster_edges ce
            JOIN clusters c
              ON c.cluster_id = CASE WHEN ce.src_cluster_id = ? THEN ce.dst_cluster_id ELSE ce.src_cluster_id END
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE ce.src_cluster_id = ? OR ce.dst_cluster_id = ?
            ORDER BY ce.weight DESC
            LIMIT 15
            """,
            (cluster_id, cluster_id, cluster_id, cluster_id),
        ).fetchall()
        neighbors = []
        for r in neighbor_rows:
            nd = dict(r)
            nd["romanized"] = nd.get("transliteration") or self._romanize_for_domain(
                domain, nd["canonical_form"]
            )
            neighbors.append(nd)
            item["crosslink_terms"][str(nd["neighbor_id"])] = {
                "cluster_id": int(nd["neighbor_id"]),
                "canonical_form": nd["canonical_form"],
                "romanized": nd["romanized"],
                "variant_key": nd["variant_key"],
                "doc_count": int(nd["doc_count"]),
                "total_occurrences": int(nd["total_occurrences"]),
                "attestation_kind": nd["attestation_kind"],
                "english_gloss": nd.get("english_gloss") or "",
                "transliteration": nd.get("transliteration") or "",
                "category": nd.get("category") or "",
                "summary": nd.get("summary") or "",
                "is_mystery": bool(nd.get("is_mystery")),
            }
        item["guild_neighbors"] = neighbors
        return item

    def get_analyzed_tooltip_terms(
        self, domain: str, exclude_cluster_id: int | None = None, limit: int = 400
    ) -> dict[int, dict[str, Any]]:
        """Return tooltip metadata for all analyzed clusters in a domain."""
        rows = self.conn.execute(
            """
            SELECT
                c.cluster_id, c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences,
                c.attestation_kind, d.english_gloss, d.transliteration, d.category, d.summary, d.is_mystery
            FROM dossiers d
            JOIN clusters c ON c.cluster_id = d.cluster_id
            WHERE c.domain = ? AND c.near_known_flag = 0
              AND d.english_gloss IS NOT NULL AND d.english_gloss != ''
            LIMIT ?
            """,
            (domain, limit),
        ).fetchall()
        out: dict[int, dict[str, Any]] = {}
        for r in rows:
            cid = int(r["cluster_id"])
            if exclude_cluster_id is not None and cid == exclude_cluster_id:
                continue
            rom = r["transliteration"] or self._romanize_for_domain(domain, r["canonical_form"])
            out[cid] = {
                "cluster_id": cid,
                "canonical_form": r["canonical_form"],
                "romanized": rom,
                "variant_key": r["variant_key"],
                "doc_count": int(r["doc_count"]),
                "total_occurrences": int(r["total_occurrences"]),
                "attestation_kind": r["attestation_kind"],
                "english_gloss": r["english_gloss"] or "",
                "transliteration": r["transliteration"] or "",
                "category": r["category"] or "",
                "summary": r["summary"] or "",
                "is_mystery": bool(r["is_mystery"]),
            }
        return out

    def get_passage_crosslinks(
        self,
        passage_ids: list[int],
        domain: str,
        exclude_cluster_id: int | None = None,
    ) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
        """Find all other clean rare clusters co-occurring in the given passages + their tooltip metadata."""
        if not passage_ids:
            return {}, {}
        placeholders = ",".join("?" for _ in passage_ids)
        rows = self.conn.execute(
            f"""
            SELECT DISTINCT
                o.passage_id, o.cluster_id, o.surface_form,
                c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences, c.attestation_kind,
                d.english_gloss, d.transliteration, d.category, d.summary, d.is_mystery
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE o.passage_id IN ({placeholders})
              AND c.domain = ?
              AND c.near_known_flag = 0
            """,
            [*passage_ids, domain],
        ).fetchall()

        terms: dict[int, dict[str, Any]] = {}
        by_passage: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            cid = int(r["cluster_id"])
            if exclude_cluster_id is not None and cid == exclude_cluster_id:
                continue
            pid = int(r["passage_id"])
            if cid not in terms:
                rom = r["transliteration"] or self._romanize_for_domain(domain, r["canonical_form"])
                terms[cid] = {
                    "cluster_id": cid,
                    "canonical_form": r["canonical_form"],
                    "romanized": rom,
                    "variant_key": r["variant_key"],
                    "doc_count": int(r["doc_count"]),
                    "total_occurrences": int(r["total_occurrences"]),
                    "attestation_kind": r["attestation_kind"],
                    "english_gloss": r["english_gloss"] or "",
                    "transliteration": r["transliteration"] or "",
                    "category": r["category"] or "",
                    "summary": r["summary"] or "",
                    "is_mystery": bool(r["is_mystery"]),
                }
            by_passage.setdefault(pid, []).append(
                {"cluster_id": cid, "surface_form": r["surface_form"]}
            )
        return terms, by_passage

    def resolve_english_crosslinks_for_passage(
        self,
        english_text: str,
        domain: str = "arabic_premodern",
        passage_id: int | None = None,
        exclude_cluster_id: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Resolve clickable cross-links & tooltip metadata for any newly translated English snippet."""
        terms: dict[int, dict[str, Any]] = {}
        passage_cids: set[int] = set()
        if passage_id is not None:
            p_terms, _ = self.get_passage_crosslinks(
                [passage_id], domain=domain, exclude_cluster_id=exclude_cluster_id
            )
            passage_cids = set(p_terms.keys())
            terms.update(p_terms)
        analyzed = self.get_analyzed_tooltip_terms(domain=domain, exclude_cluster_id=exclude_cluster_id)
        for tid, tmeta in analyzed.items():
            terms.setdefault(tid, tmeta)
        # Also include top widespread rare terms so common drugs (ghariqun, irsa, frasiyon) link even without passage_id
        if passage_id is None:
            for c in self.top_clusters(domain=domain, limit=250, exclude_near_known=True):
                cid = int(c["cluster_id"])
                if exclude_cluster_id is not None and cid == exclude_cluster_id:
                    continue
                terms.setdefault(
                    cid,
                    {
                        "cluster_id": cid,
                        "canonical_form": c["canonical_form"],
                        "romanized": c["romanized"],
                        "variant_key": c["variant_key"],
                        "doc_count": int(c["doc_count"]),
                        "total_occurrences": int(c["total_occurrences"]),
                        "attestation_kind": c["attestation_kind"],
                        "english_gloss": c.get("english_gloss") or "",
                        "transliteration": c.get("transliteration") or "",
                        "category": c.get("category") or "",
                        "summary": "",
                        "is_mystery": bool(c.get("is_mystery")),
                    },
                )

        # When passage_id is known, only terms actually attested in that passage allow fuzzy phonetic matching;
        # global analyzed glossary entries outside the passage require exact folded/transliterated matches.
        tagged_terms = [
            {**tmeta, "_in_passage": (passage_id is None or tid in passage_cids)}
            for tid, tmeta in terms.items()
        ]
        candidates = prepare_crosslink_candidates(tagged_terms)
        links = find_english_crosslinks(english_text, candidates, exclude_cluster_id=exclude_cluster_id)
        used_terms = {str(lk["cluster_id"]): terms[lk["cluster_id"]] for lk in links if lk["cluster_id"] in terms}
        return links, used_terms

    def cluster_samples(self, cluster_id: int, per_doc: int = 1, max_docs: int = 6) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT
                o.occ_id, o.doc_id, o.passage_id, o.surface_form, o.normalized_form,
                o.context_before, o.context_after, o.bbox_json,
                d.title, d.author, d.date_ah, d.region, d.genre,
                p.seq_idx, p.heading, p.page_ref
            FROM occurrences o
            JOIN documents d ON d.doc_id = o.doc_id
            JOIN passages p ON p.passage_id = o.passage_id
            WHERE o.cluster_id = ?
            ORDER BY d.date_ah ASC NULLS LAST, o.doc_id, o.occ_id
            """,
            (cluster_id,),
        ).fetchall()
        seen_docs: dict[str, int] = {}
        samples: list[dict[str, Any]] = []
        for r in rows:
            did = r["doc_id"]
            if seen_docs.get(did, 0) >= per_doc:
                continue
            if did not in seen_docs and len(seen_docs) >= max_docs:
                continue
            seen_docs[did] = seen_docs.get(did, 0) + 1
            samples.append(dict(r))
        return samples

    def shared_text_pairs(self, domain: str = "arabic_premodern", limit: int = 25) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT
                src_doc_id AS doc_a,
                dst_doc_id AS doc_b,
                shared_cluster_count AS shared_clusters,
                ROUND(weight, 2) AS weighted_score,
                edge_type,
                top_terms_json
            FROM doc_edges
            WHERE domain = ?
            ORDER BY weight DESC, shared_cluster_count DESC
            LIMIT ?
            """,
            (domain, limit),
        ).fetchall()
        if rows:
            out = []
            for r in rows:
                d = dict(r)
                d["top_terms"] = json.loads(d.pop("top_terms_json", "[]"))
                out.append(d)
            return out
        # Fallback if network hasn't been materialized yet
        fallback = self.conn.execute(
            """
            WITH doc_clusters AS (
                SELECT DISTINCT o.doc_id, o.cluster_id, c.idf_score
                FROM occurrences o
                JOIN clusters c ON c.cluster_id = o.cluster_id
                WHERE c.domain = ? AND c.near_known_flag = 0
            )
            SELECT
                a.doc_id AS doc_a,
                b.doc_id AS doc_b,
                COUNT(*) AS shared_clusters,
                ROUND(SUM(a.idf_score), 2) AS weighted_score
            FROM doc_clusters a
            JOIN doc_clusters b ON a.cluster_id = b.cluster_id AND a.doc_id < b.doc_id
            GROUP BY a.doc_id, b.doc_id
            ORDER BY weighted_score DESC, shared_clusters DESC
            LIMIT ?
            """,
            (domain, limit),
        ).fetchall()
        return [dict(r) for r in fallback]

    def get_text_network(
        self,
        domain: str = "arabic_premodern",
        min_shared: int = 2,
        mode: str = "raw",
        top_k: int = 3,
        min_containment: float = 0.25,
        source_types: list[str] | None = None,
        disciplines: list[str] | None = None,
        genizah_bridges_only: bool = False,
        hide_isolated: bool = False,
    ) -> dict[str, Any]:
        all_nodes = [
            dict(r)
            for r in self.conn.execute(
                """
                SELECT doc_id, uri, title, author, date_ah, region, source_type, discipline, token_count, community_id
                FROM documents
                WHERE domain = ?
                ORDER BY date_ah ASC NULLS LAST, doc_id
                """,
                (domain,),
            ).fetchall()
        ]
        # Clean rare-cluster count per document (for length-normalized containment %)
        doc_cluster_counts: dict[str, int] = {
            r["doc_id"]: int(r["n"])
            for r in self.conn.execute(
                """
                SELECT o.doc_id, COUNT(DISTINCT o.cluster_id) AS n
                FROM occurrences o
                JOIN clusters c ON c.cluster_id = o.cluster_id
                WHERE c.domain = ? AND c.near_known_flag = 0
                GROUP BY o.doc_id
                """,
                (domain,),
            ).fetchall()
        }

        allowed_sources = {s.strip() for s in source_types if s.strip()} if source_types else None
        allowed_discs = {d.strip() for d in disciplines if d.strip()} if disciplines else None
        candidate_nodes = list(all_nodes)
        if allowed_sources is not None:
            candidate_nodes = [n for n in candidate_nodes if (n.get("source_type") or "openiti") in allowed_sources]
        if allowed_discs is not None:
            candidate_nodes = [n for n in candidate_nodes if (n.get("discipline") or "medicine") in allowed_discs]

        node_by_id = {n["doc_id"]: n for n in candidate_nodes}
        for n in candidate_nodes:
            n["clean_cluster_count"] = doc_cluster_counts.get(n["doc_id"], 0)

        # Fetch stored edges above base min_shared floor
        base_min = max(1, min_shared) if mode == "raw" else max(1, min(min_shared, 2))
        raw_edges: list[dict[str, Any]] = []
        stored_deg: dict[str, int] = {}
        for r in self.conn.execute(
            """
            SELECT src_doc_id, dst_doc_id, weight, shared_cluster_count,
                   independent_shared, reuse_shared, edge_type, top_terms_json
            FROM doc_edges
            WHERE domain = ? AND shared_cluster_count >= ?
            ORDER BY weight DESC
            """,
            (domain, base_min),
        ).fetchall():
            u, v = r["src_doc_id"], r["dst_doc_id"]
            if u not in node_by_id or v not in node_by_id:
                continue
            stored_deg[u] = stored_deg.get(u, 0) + 1
            stored_deg[v] = stored_deg.get(v, 0) + 1
            ca = max(1, doc_cluster_counts.get(u, 0))
            cb = max(1, doc_cluster_counts.get(v, 0))
            containment = round(min(1.0, int(r["shared_cluster_count"]) / min(ca, cb)), 3)
            item = dict(r)
            item["top_terms"] = json.loads(item.pop("top_terms_json", "[]"))
            item["containment"] = containment
            raw_edges.append(item)

        # Optional: when viewing Cairo Genizah alongside books, focus Genizah on cross-dataset bridges
        non_genizah_present = any((n.get("source_type") or "openiti") != "genizah_pgp" for n in candidate_nodes)
        if genizah_bridges_only and non_genizah_present:
            bridging_genizah: set[str] = set()
            for e in raw_edges:
                su = node_by_id[e["src_doc_id"]].get("source_type") or "openiti"
                sv = node_by_id[e["dst_doc_id"]].get("source_type") or "openiti"
                if su == "genizah_pgp" and sv != "genizah_pgp":
                    bridging_genizah.add(e["src_doc_id"])
                elif sv == "genizah_pgp" and su != "genizah_pgp":
                    bridging_genizah.add(e["dst_doc_id"])
            raw_edges = [
                e
                for e in raw_edges
                if not (
                    (node_by_id[e["src_doc_id"]].get("source_type") == "genizah_pgp" and e["src_doc_id"] not in bridging_genizah)
                    or (node_by_id[e["dst_doc_id"]].get("source_type") == "genizah_pgp" and e["dst_doc_id"] not in bridging_genizah)
                    or (
                        node_by_id[e["src_doc_id"]].get("source_type") == "genizah_pgp"
                        and node_by_id[e["dst_doc_id"]].get("source_type") == "genizah_pgp"
                    )
                )
            ]

        # Apply edge-filtering mode
        if mode == "top_k":
            k = max(1, int(top_k))
            by_node: dict[str, list[dict[str, Any]]] = {}
            for e in raw_edges:
                by_node.setdefault(e["src_doc_id"], []).append(e)
                by_node.setdefault(e["dst_doc_id"], []).append(e)
            kept_pairs: set[tuple[str, str]] = set()
            for did, elist in by_node.items():
                # Rank by IDF weight, breaking ties by containment so short texts keep best links
                elist.sort(key=lambda x: (-float(x["weight"]), -float(x["containment"])))
                for e in elist[:k]:
                    kept_pairs.add((e["src_doc_id"], e["dst_doc_id"]))
            edges = [e for e in raw_edges if (e["src_doc_id"], e["dst_doc_id"]) in kept_pairs]
        elif mode == "containment":
            thresh = max(0.01, min(1.0, float(min_containment)))
            edges = [e for e in raw_edges if float(e["containment"]) >= thresh]
        else:
            edges = [e for e in raw_edges if int(e["shared_cluster_count"]) >= min_shared]

        connected_ids: set[str] = set()
        for e in edges:
            connected_ids.add(e["src_doc_id"])
            connected_ids.add(e["dst_doc_id"])

        isolated_nodes: list[dict[str, Any]] = []
        visible_nodes: list[dict[str, Any]] = []
        for n in candidate_nodes:
            did = n["doc_id"]
            if did in connected_ids:
                visible_nodes.append(n)
            else:
                reason = "below_threshold"
                if n["clean_cluster_count"] == 0:
                    reason = "no_rare_clusters"
                elif stored_deg.get(did, 0) == 0:
                    reason = "no_shared_pairs"
                elif genizah_bridges_only and (n.get("source_type") == "genizah_pgp"):
                    reason = "genizah_only_no_book_bridge"
                isolated_nodes.append(
                    {
                        "doc_id": did,
                        "title": n.get("title") or did,
                        "date_ah": n.get("date_ah"),
                        "region": n.get("region") or "",
                        "source_type": n.get("source_type") or "openiti",
                        "token_count": int(n.get("token_count") or 0),
                        "clean_cluster_count": n["clean_cluster_count"],
                        "stored_edges": stored_deg.get(did, 0),
                        "reason": reason,
                    }
                )
                if not hide_isolated:
                    visible_nodes.append(n)

        isolated_nodes.sort(key=lambda x: (-x["stored_edges"], -x["clean_cluster_count"], -x["token_count"]))
        return {
            "nodes": visible_nodes,
            "edges": edges,
            "isolated_nodes": isolated_nodes,
            "stats": {
                "total_candidate_docs": len(candidate_nodes),
                "visible_nodes": len(visible_nodes),
                "connected_nodes": len(connected_ids),
                "hidden_isolated": len(isolated_nodes) if hide_isolated else 0,
                "isolated_total": len(isolated_nodes),
                "visible_edges": len(edges),
                "mode": mode,
            },
        }

    def get_guild_network(
        self,
        domain: str = "arabic_premodern",
        limit_nodes: int = 90,
        min_docs: int = 2,
        max_docs: int | None = None,
        min_co_docs: int = 2,
        discipline: str | None = None,
    ) -> dict[str, Any]:
        clusters = self.top_clusters(
            domain=domain,
            limit=limit_nodes,
            exclude_near_known=True,
            min_docs=min_docs,
            max_docs=max_docs,
            discipline=discipline or None,
        )
        cids = [c["cluster_id"] for c in clusters]
        if not cids:
            return {"nodes": [], "edges": []}
        placeholders = ",".join("?" for _ in cids)
        edges = [
            dict(r)
            for r in self.conn.execute(
                f"""
                SELECT src_cluster_id, dst_cluster_id, weight, co_passage_count, co_doc_count
                FROM cluster_edges
                WHERE domain = ?
                  AND co_doc_count >= ?
                  AND src_cluster_id IN ({placeholders})
                  AND dst_cluster_id IN ({placeholders})
                ORDER BY weight DESC
                LIMIT 350
                """,
                [domain, min_co_docs, *cids, *cids],
            ).fetchall()
        ]
        return {"nodes": clusters, "edges": edges}

    def list_loaded_domains(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT domain, COUNT(*) AS documents, COALESCE(SUM(token_count), 0) AS tokens
            FROM documents
            GROUP BY domain
            ORDER BY domain
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_occurrence_bbox(self, occ_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT bbox_json FROM occurrences WHERE occ_id = ?", (occ_id,)
        ).fetchone()
        if not row or not row["bbox_json"]:
            return None
        return json.loads(row["bbox_json"])

    def search_passages(
        self, query: str, domain: str = "arabic_premodern", limit: int = 25
    ) -> list[dict[str, Any]]:
        cleaned = query.strip().replace('"', "")
        if not cleaned:
            return []
        rows = self.conn.execute(
            """
            SELECT
                p.passage_id, p.doc_id, p.heading, p.page_ref,
                snippet(passages_fts, 0, '<mark>', '</mark>', '…', 24) AS snippet,
                d.title, d.author, d.date_ah, d.region
            FROM passages_fts
            JOIN passages p ON p.passage_id = passages_fts.rowid
            JOIN documents d ON d.doc_id = p.doc_id
            WHERE passages_fts MATCH ? AND d.domain = ?
            LIMIT ?
            """,
            (f'"{cleaned}"', domain, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------- Research Hypotheses Memory
    def upsert_hypothesis(
        self,
        hyp_id: str,
        title: str,
        claim: str,
        domain: str = "arabic_premodern",
        variant_key: str = "",
        canonical_form: str = "",
        romanized: str = "",
        status: str = "open",
        skeptic_verdict: str = "unreviewed",
        skeptic_notes: str = "",
        evidence: list[Any] | None = None,
        sources: list[Any] | None = None,
        human_verified: bool = False,
        model_used: str = "",
        run_id: str = "",
    ) -> dict[str, Any]:
        allowed_status = {"open", "supported", "refuted", "needs_expert"}
        st = status if status in allowed_status else "open"
        allowed_sk = {"survived", "downgraded", "debunked", "unreviewed"}
        sk = skeptic_verdict if skeptic_verdict in allowed_sk else "unreviewed"
        ev_json = json.dumps(evidence or [], ensure_ascii=False)
        src_json = json.dumps(sources or [], ensure_ascii=False)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO research_hypotheses (
                    hyp_id, domain, variant_key, canonical_form, romanized, title, claim,
                    status, skeptic_verdict, skeptic_notes, evidence_json, sources_json,
                    human_verified, model_used, run_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                ON CONFLICT(hyp_id) DO UPDATE SET
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE research_hypotheses.title END,
                    claim = CASE WHEN excluded.claim != '' THEN excluded.claim ELSE research_hypotheses.claim END,
                    status = excluded.status,
                    skeptic_verdict = CASE WHEN excluded.skeptic_verdict != 'unreviewed' THEN excluded.skeptic_verdict ELSE research_hypotheses.skeptic_verdict END,
                    skeptic_notes = CASE WHEN excluded.skeptic_notes != '' THEN excluded.skeptic_notes ELSE research_hypotheses.skeptic_notes END,
                    evidence_json = CASE WHEN excluded.evidence_json != '[]' THEN excluded.evidence_json ELSE research_hypotheses.evidence_json END,
                    sources_json = CASE WHEN excluded.sources_json != '[]' THEN excluded.sources_json ELSE research_hypotheses.sources_json END,
                    human_verified = MAX(research_hypotheses.human_verified, excluded.human_verified),
                    model_used = CASE WHEN excluded.model_used != '' THEN excluded.model_used ELSE research_hypotheses.model_used END,
                    run_id = CASE WHEN excluded.run_id != '' THEN excluded.run_id ELSE research_hypotheses.run_id END,
                    updated_at = datetime('now')
                """,
                (
                    hyp_id, domain, variant_key, canonical_form, romanized, title, claim,
                    st, sk, skeptic_notes, ev_json, src_json, int(bool(human_verified)),
                    model_used, run_id,
                ),
            )
        self.sync_curation()
        row = self.conn.execute("SELECT * FROM research_hypotheses WHERE hyp_id = ?", (hyp_id,)).fetchone()
        return self._hydrate_hypothesis(row)  # type: ignore[arg-type]

    @staticmethod
    def _hydrate_hypothesis(row: Any) -> dict[str, Any]:
        d = dict(row)
        try:
            d["evidence"] = json.loads(d.pop("evidence_json", "[]") or "[]")
        except Exception:
            d["evidence"] = []
        try:
            d["sources"] = json.loads(d.pop("sources_json", "[]") or "[]")
        except Exception:
            d["sources"] = []
        d["human_verified"] = bool(d.get("human_verified"))
        return d

    def list_hypotheses(
        self,
        domain: str | None = None,
        status: str | None = None,
        limit: int = 60,
    ) -> list[dict[str, Any]]:
        where, params = ["1=1"], []
        if domain:
            where.append("domain = ?")
            params.append(domain)
        if status:
            where.append("status = ?")
            params.append(status)
        rows = self.conn.execute(
            f"SELECT * FROM research_hypotheses WHERE {' AND '.join(where)} ORDER BY updated_at DESC LIMIT ?",
            [*params, limit],
        ).fetchall()
        return [self._hydrate_hypothesis(r) for r in rows]

    def update_hypothesis_status(
        self,
        hyp_id: str,
        status: str,
        note: str = "",
        human_verified: bool | None = None,
    ) -> dict[str, Any] | None:
        allowed_status = {"open", "supported", "refuted", "needs_expert"}
        if status not in allowed_status:
            raise ValueError(f"Invalid hypothesis status: {status}")
        row = self.conn.execute("SELECT * FROM research_hypotheses WHERE hyp_id = ?", (hyp_id,)).fetchone()
        if not row:
            return None
        prev_notes = str(row["skeptic_notes"] or "")
        new_notes = (f"{prev_notes}\n[Update] {note}".strip() if note else prev_notes)
        hv = int(row["human_verified"]) if human_verified is None else int(bool(human_verified))
        with self.conn:
            self.conn.execute(
                "UPDATE research_hypotheses SET status = ?, skeptic_notes = ?, human_verified = ?, updated_at = datetime('now') WHERE hyp_id = ?",
                (status, new_notes, hv, hyp_id),
            )
        self.sync_curation()
        fresh = self.conn.execute("SELECT * FROM research_hypotheses WHERE hyp_id = ?", (hyp_id,)).fetchone()
        return self._hydrate_hypothesis(fresh) if fresh else None

    def delete_hypothesis(self, hyp_id: str) -> bool:
        with self.conn:
            cur = self.conn.execute("DELETE FROM research_hypotheses WHERE hyp_id = ?", (hyp_id,))
        if cur.rowcount > 0:
            self.sync_curation()
            return True
        return False

    def hypothesis_stats(self, domain: str | None = None) -> dict[str, int]:
        if domain:
            rows = self.conn.execute(
                "SELECT status, COUNT(*) n FROM research_hypotheses WHERE domain = ? GROUP BY status", (domain,)
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT status, COUNT(*) n FROM research_hypotheses GROUP BY status"
            ).fetchall()
        out = {"open": 0, "supported": 0, "refuted": 0, "needs_expert": 0, "total": 0}
        for r in rows:
            st = str(r["status"])
            cnt = int(r["n"])
            if st in out:
                out[st] = cnt
            out["total"] += cnt
        return out
