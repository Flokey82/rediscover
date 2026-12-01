"""Indexed SQLite Dictionary Store (`data/vocabs/dictionaries.sqlite`).

Replaces multi-hundred-megabyte in-memory JSON dictionary dicts (~1–2 GB Python RAM and
multi-second reloads per domain switch) with a single indexed read-only SQLite store
requiring <5 MB RAM and <1 ms `stats()` / term lookups across arbitrarily many languages.

Provides lightweight Pythonic proxy views (`SQLiteTermSet`, `SQLiteKeyMap`, `SQLiteGlossMap`)
so `OfficialDictionaryIndex`, `ClassicalDictionaryIndex`, and `SanskritDictionaryIndex` work
transparently with zero behavioral drift and full fallback to JSON for unit tests.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


DICT_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS dict_meta (
    domain TEXT PRIMARY KEY,
    source_mtime REAL NOT NULL DEFAULT 0,
    sources_json TEXT NOT NULL DEFAULT '[]',
    counts_json TEXT NOT NULL DEFAULT '{}',
    built_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS dict_terms (
    domain TEXT NOT NULL,
    tier TEXT NOT NULL,
    form TEXT NOT NULL,
    PRIMARY KEY (domain, tier, form)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS dict_glosses (
    domain TEXT NOT NULL,
    form TEXT NOT NULL,
    gloss TEXT NOT NULL,
    PRIMARY KEY (domain, form)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS dict_senses (
    domain TEXT NOT NULL,
    form TEXT NOT NULL,
    source TEXT NOT NULL,
    gloss TEXT NOT NULL,
    PRIMARY KEY (domain, form, source)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS dict_keys (
    domain TEXT NOT NULL,
    kind TEXT NOT NULL,
    key_str TEXT NOT NULL,
    sample TEXT NOT NULL,
    PRIMARY KEY (domain, kind, key_str)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS morpheus_greek (
    form TEXT PRIMARY KEY,
    lemma TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS morpheus_latin (
    form TEXT PRIMARY KEY,
    lemma TEXT NOT NULL
) WITHOUT ROWID;
"""


class SQLiteDictionaryHandle:
    """Thread-safe shared connection wrapper for `dictionaries.sqlite`."""

    _instances: dict[str, "SQLiteDictionaryHandle"] = {}
    _inst_lock = threading.Lock()

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._local = threading.local()

    @classmethod
    def get(cls, db_path: Path) -> "SQLiteDictionaryHandle":
        key = str(Path(db_path).resolve())
        with cls._inst_lock:
            h = cls._instances.get(key)
            if h is None:
                h = cls(Path(db_path))
                cls._instances[key] = h
            return h

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
            c.execute("PRAGMA cache_size = -8000;")  # 8 MB page cache max
            c.execute("PRAGMA temp_store = MEMORY;")
            self._local.conn = c
        return c

    def get_meta(self, domain: str) -> dict[str, Any] | None:
        try:
            row = self.conn().execute(
                "SELECT source_mtime, sources_json, counts_json FROM dict_meta WHERE domain = ?",
                (domain,),
            ).fetchone()
        except sqlite3.Error:
            return None
        if not row:
            return None
        return {
            "source_mtime": float(row[0] or 0.0),
            "sources": json.loads(row[1] or "[]"),
            "counts": json.loads(row[2] or "{}"),
        }


class SQLiteTermSet:
    """Zero-RAM set-like view (`term in pool`) backed by `dict_terms` WITHOUT ROWID B-tree."""

    def __init__(self, handle: SQLiteDictionaryHandle, domain: str, tier: str) -> None:
        self._handle = handle
        self._domain = domain
        self._tier = tier

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, str) or not item:
            return False
        row = self._handle.conn().execute(
            "SELECT 1 FROM dict_terms WHERE domain = ? AND tier = ? AND form = ? LIMIT 1",
            (self._domain, self._tier, item),
        ).fetchone()
        return row is not None

    def __bool__(self) -> bool:
        row = self._handle.conn().execute(
            "SELECT 1 FROM dict_terms WHERE domain = ? AND tier = ? LIMIT 1",
            (self._domain, self._tier),
        ).fetchone()
        return row is not None

    def prefix_matches(self, prefix: str, limit: int = 12) -> list[str]:
        """Fast O(log N) B-tree prefix range lookup for concatenated multi-word headwords (e.g. 'taminia' -> 'taminiauva')."""
        if not prefix or len(prefix) < 4:
            return []
        rows = self._handle.conn().execute(
            "SELECT form FROM dict_terms WHERE domain = ? AND tier = ? AND form >= ? AND form < ? LIMIT ?",
            (self._domain, self._tier, prefix, prefix + "\uffff", limit),
        ).fetchall()
        return [str(r[0]) for r in rows]


class SQLiteGlossMap:
    """Zero-RAM dict-like view (`glosses.get(term)` / `term in glosses`) backed by `dict_glosses`."""

    def __init__(self, handle: SQLiteDictionaryHandle, domain: str) -> None:
        self._handle = handle
        self._domain = domain

    def get(self, key: str, default: Any = None) -> Any:
        if not key:
            return default
        row = self._handle.conn().execute(
            "SELECT gloss FROM dict_glosses WHERE domain = ? AND form = ? LIMIT 1",
            (self._domain, key),
        ).fetchone()
        return row[0] if row else default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.get(key) is not None

    def __getitem__(self, key: str) -> str:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val


class SQLiteKeyMap:
    """Zero-RAM dict-like view for `rasm` / `phonetic` / `stem` exemplar lookups."""

    def __init__(self, handle: SQLiteDictionaryHandle, domain: str, kind: str) -> None:
        self._handle = handle
        self._domain = domain
        self._kind = kind

    def get(self, key: str, default: Any = None) -> Any:
        if not key:
            return default
        row = self._handle.conn().execute(
            "SELECT sample FROM dict_keys WHERE domain = ? AND kind = ? AND key_str = ? LIMIT 1",
            (self._domain, self._kind, key),
        ).fetchone()
        return row[0] if row else default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.get(key) is not None

    def __getitem__(self, key: str) -> str:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val


class SQLiteMorpheusMap:
    """Zero-RAM dict-like view for Perseus Morpheus 803K Greek inflection -> lemma lookups."""

    def __init__(self, handle: SQLiteDictionaryHandle) -> None:
        self._handle = handle

    def get(self, key: str, default: Any = None) -> Any:
        if not key:
            return default
        row = self._handle.conn().execute(
            "SELECT lemma FROM morpheus_greek WHERE form = ? LIMIT 1",
            (key,),
        ).fetchone()
        return row[0] if row else default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.get(key) is not None

    def __getitem__(self, key: str) -> str:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def __bool__(self) -> bool:
        row = self._handle.conn().execute("SELECT 1 FROM morpheus_greek LIMIT 1").fetchone()
        return row is not None


class SQLiteSensesMap:
    """Zero-RAM multi-sense dictionary view (`get_all(form)`) backed by `dict_senses`."""

    def __init__(self, handle: SQLiteDictionaryHandle, domain: str) -> None:
        self._handle = handle
        self._domain = domain

    def get_all(self, form: str, limit: int = 12) -> list[dict[str, str]]:
        if not form:
            return []
        try:
            rows = self._handle.conn().execute(
                "SELECT source, gloss FROM dict_senses WHERE domain = ? AND form = ? LIMIT ?",
                (self._domain, form, limit),
            ).fetchall()
        except sqlite3.Error:
            return []
        return [{"source": str(r[0]), "gloss": str(r[1])} for r in rows]

    def get_merged(self, form: str, max_len: int = 320) -> str:
        senses = self.get_all(form)
        if not senses:
            return ""
        parts = [f"[{s['source']}] {s['gloss']}" for s in senses]
        joined = " | ".join(parts)
        return joined[:max_len] if len(joined) > max_len else joined


class SQLiteMorpheusLatinMap:
    """Zero-RAM dict-like view for Perseus Morpheus / Whitaker Latin inflection -> lemma lookups."""

    def __init__(self, handle: SQLiteDictionaryHandle) -> None:
        self._handle = handle

    def get(self, key: str, default: Any = None) -> Any:
        if not key:
            return default
        try:
            row = self._handle.conn().execute(
                "SELECT lemma FROM morpheus_latin WHERE form = ? LIMIT 1",
                (key,),
            ).fetchone()
        except sqlite3.Error:
            return default
        return row[0] if row else default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.get(key) is not None

    def __getitem__(self, key: str) -> str:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def __bool__(self) -> bool:
        try:
            row = self._handle.conn().execute("SELECT 1 FROM morpheus_latin LIMIT 1").fetchone()
            return row is not None
        except sqlite3.Error:
            return False


def resolve_sqlite_dict_path(vdir: Path) -> Path | None:
    """Prefer `dictionaries_v2.sqlite` when newer/present so live server holds on `dictionaries.sqlite` never block upgrades."""
    v2 = vdir / "dictionaries_v2.sqlite"
    v1 = vdir / "dictionaries.sqlite"
    if v2.exists() and (not v1.exists() or v2.stat().st_mtime >= v1.stat().st_mtime):
        return v2
    if v1.exists():
        return v1
    return None


def sqlite_dict_ready(index_path: Path, domain: str) -> tuple[SQLiteDictionaryHandle, dict[str, Any]] | None:
    """Return `(handle, meta)` if `dictionaries[_v2].sqlite` next to `index_path` is fresh for `domain`."""
    db_path = resolve_sqlite_dict_path(index_path.parent)
    if db_path is None:
        return None
    handle = SQLiteDictionaryHandle.get(db_path)
    meta = handle.get_meta(domain)
    if not meta:
        return None
    if index_path.exists():
        if index_path.stat().st_mtime > meta["source_mtime"] + 1.0:
            return None
    return handle, meta


def compile_vocabs_to_sqlite(
    vocabs_dir: Path | str = Path("data/vocabs"),
    target_filename: str = "dictionaries.sqlite",
    fallback_v2_on_lock: bool = True,
) -> dict[str, Any]:
    """Compile all `official_dict*.json`, `extra_senses_*.json`, and `morpheus_*_lemmas.json` into SQLite."""
    from rediscover.domains.classical_dictionaries import inflection_stem

    vdir = Path(vocabs_dir)
    db_path = vdir / target_filename
    tmp_path = vdir / f"{target_filename}.tmp"
    if tmp_path.exists():
        tmp_path.unlink()

    t0 = time.perf_counter()
    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA cache_size = -64000;")
    conn.executescript(DICT_SCHEMA)

    summary: dict[str, Any] = {}

    def _insert_batches(sql: str, rows_iter, batch_size: int = 25000) -> int:
        buf = []
        total = 0
        for r in rows_iter:
            buf.append(r)
            if len(buf) >= batch_size:
                conn.executemany(sql, buf)
                total += len(buf)
                buf.clear()
        if buf:
            conn.executemany(sql, buf)
            total += len(buf)
        return total

    def _load_extra_senses(dom: str) -> int:
        """Load optional `extra_senses_<domain>.json` ({form: [[source, gloss], ...]}) and extra tiers."""
        sp = vdir / f"extra_senses_{dom}.json"
        if not sp.exists():
            return 0
        raw = json.loads(sp.read_text(encoding="utf-8"))
        senses_map = raw.get("senses") if isinstance(raw, dict) and "senses" in raw else raw
        rows = []
        if isinstance(senses_map, dict):
            for form, entries in senses_map.items():
                if not form or not isinstance(entries, list):
                    continue
                for item in entries:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        src, gl = str(item[0]).strip(), str(item[1]).strip()
                        if src and gl:
                            rows.append((dom, form, src, gl[:500]))
                    elif isinstance(item, dict):
                        src = str(item.get("source") or "").strip()
                        gl = str(item.get("gloss") or "").strip()
                        if src and gl:
                            rows.append((dom, form, src, gl[:500]))
        return _insert_batches(
            "INSERT OR IGNORE INTO dict_senses (domain, form, source, gloss) VALUES (?, ?, ?, ?)",
            rows,
        )

    # 1. Arabic Official Dictionaries
    ar_json = vdir / "official_dictionaries.json"
    if ar_json.exists():
        data = json.loads(ar_json.read_text(encoding="utf-8"))
        dom = "arabic_premodern"
        n_c = _insert_batches(
            "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
            ((dom, "classical", t) for t in data.get("classical", []) if t),
        )
        n_d = _insert_batches(
            "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
            ((dom, "dozy", t) for t in data.get("dozy", []) if t),
        )
        n_w = _insert_batches(
            "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
            ((dom, "wiktionary", t) for t in data.get("wiktionary", []) if t),
        )
        n_extra_tiers = 0
        for extra_tier in ("persian", "hebrew_aramaic", "medical", "lane"):
            vals = data.get(extra_tier) or []
            if vals:
                n_extra_tiers += _insert_batches(
                    "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
                    ((dom, extra_tier, t) for t in vals if t),
                )
        n_g = _insert_batches(
            "INSERT OR IGNORE INTO dict_glosses (domain, form, gloss) VALUES (?, ?, ?)",
            ((dom, k, v) for k, v in (data.get("wiktionary_glosses") or {}).items() if k and v),
        )
        # Seed dict_senses from primary glosses + multi_senses + extra sidecar
        n_senses = _insert_batches(
            "INSERT OR IGNORE INTO dict_senses (domain, form, source, gloss) VALUES (?, ?, ?, ?)",
            ((dom, k, "Wiktionary/Primary", v[:500]) for k, v in (data.get("wiktionary_glosses") or {}).items() if k and v),
        )
        if isinstance(data.get("multi_senses"), dict):
            n_senses += _insert_batches(
                "INSERT OR IGNORE INTO dict_senses (domain, form, source, gloss) VALUES (?, ?, ?, ?)",
                (
                    (dom, form, str(src), str(gl)[:500])
                    for form, items in data["multi_senses"].items()
                    for src, gl in items
                    if form and src and gl
                ),
            )
        n_senses += _load_extra_senses(dom)
        n_r = _insert_batches(
            "INSERT OR IGNORE INTO dict_keys (domain, kind, key_str, sample) VALUES (?, ?, ?, ?)",
            ((dom, "rasm", k, v) for k, v in (data.get("rasm_samples") or {}).items() if k and v),
        )
        conn.execute(
            "INSERT OR REPLACE INTO dict_meta (domain, source_mtime, sources_json, counts_json) VALUES (?, ?, ?, ?)",
            (dom, ar_json.stat().st_mtime, json.dumps(data.get("sources", []), ensure_ascii=False), json.dumps(data.get("counts", {}), ensure_ascii=False)),
        )
        summary[dom] = {"classical": n_c, "dozy": n_d, "wiktionary": n_w, "extra_tiers": n_extra_tiers, "glosses": n_g, "senses": n_senses, "rasm": n_r}

    # 2. Greek & Latin Classical Dictionaries (+ precomputed stem_samples!)
    for dom, fname in (("greek_ancient", "official_dict_greek.json"), ("latin_medieval", "official_dict_latin.json")):
        p = vdir / fname
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        cls_list = data.get("classical", [])
        wkt_list = data.get("wiktionary", [])
        med_list = data.get("medieval", [])
        n_c = _insert_batches(
            "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
            ((dom, "classical", t) for t in cls_list if t),
        )
        n_w = _insert_batches(
            "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
            ((dom, "wiktionary", t) for t in wkt_list if t),
        )
        n_med = _insert_batches(
            "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
            ((dom, "medieval", t) for t in med_list if t),
        )
        n_g = _insert_batches(
            "INSERT OR IGNORE INTO dict_glosses (domain, form, gloss) VALUES (?, ?, ?)",
            ((dom, k, v) for k, v in (data.get("glosses") or {}).items() if k and v),
        )
        default_src = "LSJ/Wiktionary" if dom == "greek_ancient" else "Lewis & Short/Wiktionary"
        n_senses = _insert_batches(
            "INSERT OR IGNORE INTO dict_senses (domain, form, source, gloss) VALUES (?, ?, ?, ?)",
            ((dom, k, default_src, v[:500]) for k, v in (data.get("glosses") or {}).items() if k and v),
        )
        if isinstance(data.get("multi_senses"), dict):
            n_senses += _insert_batches(
                "INSERT OR IGNORE INTO dict_senses (domain, form, source, gloss) VALUES (?, ?, ?, ?)",
                (
                    (dom, form, str(src), str(gl)[:500])
                    for form, items in data["multi_senses"].items()
                    for src, gl in items
                    if form and src and gl
                ),
            )
        n_senses += _load_extra_senses(dom)
        n_p = _insert_batches(
            "INSERT OR IGNORE INTO dict_keys (domain, kind, key_str, sample) VALUES (?, ?, ?, ?)",
            ((dom, "phonetic", k, v) for k, v in (data.get("phonetic_samples") or {}).items() if k and v),
        )
        stems: dict[str, str] = {}
        for pool in (cls_list, med_list, wkt_list):
            for term in pool:
                st = inflection_stem(term, dom)
                if len(st) >= 4 and st not in stems:
                    stems[st] = term
        n_s = _insert_batches(
            "INSERT OR IGNORE INTO dict_keys (domain, kind, key_str, sample) VALUES (?, ?, ?, ?)",
            ((dom, "stem", k, v) for k, v in stems.items()),
        )
        conn.execute(
            "INSERT OR REPLACE INTO dict_meta (domain, source_mtime, sources_json, counts_json) VALUES (?, ?, ?, ?)",
            (dom, p.stat().st_mtime, json.dumps(data.get("sources", []), ensure_ascii=False), json.dumps(data.get("counts", {}), ensure_ascii=False)),
        )
        summary[dom] = {"classical": n_c, "wiktionary": n_w, "medieval": n_med, "glosses": n_g, "senses": n_senses, "phonetic": n_p, "stems": n_s}

    # 3. Sanskrit Cologne Dictionaries (+ Kaikki)
    sk_json = vdir / "official_dict_sanskrit.json"
    if sk_json.exists():
        data = json.loads(sk_json.read_text(encoding="utf-8"))
        dom = "sanskrit_ayurveda"
        n_c = _insert_batches(
            "INSERT OR IGNORE INTO dict_terms (domain, tier, form) VALUES (?, ?, ?)",
            ((dom, "classical", t) for t in data.get("classical", []) if t),
        )
        n_g = _insert_batches(
            "INSERT OR IGNORE INTO dict_glosses (domain, form, gloss) VALUES (?, ?, ?)",
            ((dom, k, v) for k, v in (data.get("glosses") or {}).items() if k and v),
        )
        n_senses = _insert_batches(
            "INSERT OR IGNORE INTO dict_senses (domain, form, source, gloss) VALUES (?, ?, ?, ?)",
            ((dom, k, "Cologne CSL", v[:500]) for k, v in (data.get("glosses") or {}).items() if k and v),
        )
        if isinstance(data.get("multi_senses"), dict):
            n_senses += _insert_batches(
                "INSERT OR IGNORE INTO dict_senses (domain, form, source, gloss) VALUES (?, ?, ?, ?)",
                (
                    (dom, form, str(src), str(gl)[:500])
                    for form, items in data["multi_senses"].items()
                    for src, gl in items
                    if form and src and gl
                ),
            )
        n_senses += _load_extra_senses(dom)
        n_p = _insert_batches(
            "INSERT OR IGNORE INTO dict_keys (domain, kind, key_str, sample) VALUES (?, ?, ?, ?)",
            ((dom, "phonetic", k, v) for k, v in (data.get("phonetic_samples") or {}).items() if k and v),
        )
        conn.execute(
            "INSERT OR REPLACE INTO dict_meta (domain, source_mtime, sources_json, counts_json) VALUES (?, ?, ?, ?)",
            (dom, sk_json.stat().st_mtime, json.dumps(data.get("sources", []), ensure_ascii=False), json.dumps(data.get("counts", {}), ensure_ascii=False)),
        )
        summary[dom] = {"classical": n_c, "glosses": n_g, "senses": n_senses, "phonetic": n_p}

    # 4. Perseus Morpheus Greek Lemmata (803K inflections)
    mph_json = vdir / "morpheus_greek_lemmas.json"
    if mph_json.exists():
        data = json.loads(mph_json.read_text(encoding="utf-8"))
        lemmas = data.get("lemmas") if isinstance(data.get("lemmas"), dict) else data
        n_m = _insert_batches(
            "INSERT OR IGNORE INTO morpheus_greek (form, lemma) VALUES (?, ?)",
            ((k, v) for k, v in lemmas.items() if isinstance(k, str) and isinstance(v, str) and k and v),
        )
        conn.execute(
            "INSERT OR REPLACE INTO dict_meta (domain, source_mtime, sources_json, counts_json) VALUES (?, ?, ?, ?)",
            ("morpheus_greek", mph_json.stat().st_mtime, "[]", json.dumps({"inflections": n_m})),
        )
        summary["morpheus_greek"] = {"inflections": n_m}

    # 5. Perseus Morpheus / Whitaker Latin Lemmata
    mph_la_json = vdir / "morpheus_latin_lemmas.json"
    if mph_la_json.exists():
        data = json.loads(mph_la_json.read_text(encoding="utf-8"))
        lemmas = data.get("lemmas") if isinstance(data.get("lemmas"), dict) else data
        n_ml = _insert_batches(
            "INSERT OR IGNORE INTO morpheus_latin (form, lemma) VALUES (?, ?)",
            ((k, v) for k, v in lemmas.items() if isinstance(k, str) and isinstance(v, str) and k and v),
        )
        conn.execute(
            "INSERT OR REPLACE INTO dict_meta (domain, source_mtime, sources_json, counts_json) VALUES (?, ?, ?, ?)",
            ("morpheus_latin", mph_la_json.stat().st_mtime, "[]", json.dumps({"inflections": n_ml})),
        )
        summary["morpheus_latin"] = {"inflections": n_ml}

    conn.commit()
    conn.execute("PRAGMA journal_mode = DELETE;")
    conn.execute("ANALYZE;")
    conn.close()

    final_path = db_path
    try:
        tmp_path.replace(db_path)
    except PermissionError:
        if fallback_v2_on_lock and target_filename == "dictionaries.sqlite":
            final_path = vdir / "dictionaries_v2.sqlite"
            tmp_path.replace(final_path)
        else:
            raise
    # Invalidate any cached handle
    SQLiteDictionaryHandle._instances.pop(str(final_path.resolve()), None)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "db_path": str(final_path),
        "size_mb": round(final_path.stat().st_size / 1024 / 1024, 2),
        "elapsed_s": elapsed,
        "domains": summary,
    }
