"""Persistent SQLite Job Queue + Background Worker + Real-Time SSE Event Stream.

Supports queuing and live-monitoring:
  - 'dict_sync': Cross-check all clusters against official dictionaries
  - 'analyze_batch': Run Lemonade philological dossiers on targeted cluster IDs
  - 'recipe_diff_batch': Compare multi-manuscript compound recipes with Lemonade
  - 'fetch_iiif': Download folios from any open IIIF manifest (Wellcome, QDL, CUDL)
  - 'ocr_kraken': Run WSL2 Kraken HTR with ALTO-XML pixel word bounding boxes
  - 'research_plan': Execute an Autonomous Researcher plan and write a Markdown Lab Report
  - 'fair_export': Generate a FAIR Scientific Release Bundle (CSV + TEI Lex-0 + OntoLex + Lockfile)
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable


class JobManager:
    """Thread-safe SQLite-backed background job runner with live SSE subscriber broadcast."""

    def __init__(
        self,
        db_path: Path | str,
        handlers: dict[str, Callable[[dict[str, Any], Callable[[float, str], None]], dict[str, Any]]] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.handlers: dict[str, Callable[[dict[str, Any], Callable[[float, str], None]], dict[str, Any]]] = (
            dict(handlers) if handlers else {}
        )
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._cancel_ids: set[int] = set()
        self._worker: threading.Thread | None = None
        self._ensure_schema()

    def _connect(self):
        import sqlite3

        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        domain TEXT NOT NULL DEFAULT 'arabic_premodern',
                        job_type TEXT NOT NULL,
                        title TEXT NOT NULL,
                        payload_json TEXT NOT NULL DEFAULT '{}',
                        status TEXT NOT NULL DEFAULT 'queued',
                        progress REAL NOT NULL DEFAULT 0.0,
                        message TEXT NOT NULL DEFAULT 'Queued',
                        logs_json TEXT NOT NULL DEFAULT '[]',
                        result_json TEXT NOT NULL DEFAULT '{}',
                        error TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL DEFAULT (datetime('now')),
                        started_at TEXT,
                        finished_at TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at);
                    """
                )
                # Recover any jobs stranded in 'running' state from an earlier server restart
                conn.execute(
                    "UPDATE jobs SET status = 'failed', error = 'Interrupted by server restart', "
                    "finished_at = datetime('now') WHERE status = 'running'"
                )
        finally:
            conn.close()

    def register_handler(
        self,
        job_type: str,
        fn: Callable[[dict[str, Any], Callable[[float, str], None]], dict[str, Any]],
    ) -> None:
        self.handlers[job_type] = fn

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_loop, name="rediscover-job-worker", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event: dict[str, Any]) -> None:
        with self._lock:
            dead: list[queue.Queue[dict[str, Any]]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def enqueue(
        self,
        job_type: str,
        title: str,
        payload: dict[str, Any] | None = None,
        domain: str = "arabic_premodern",
    ) -> dict[str, Any]:
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO jobs (domain, job_type, title, payload_json, status, progress, message, logs_json)
                    VALUES (?, ?, ?, ?, 'queued', 0.0, 'Queued', ?)
                    """,
                    (
                        domain,
                        job_type,
                        title,
                        json.dumps(payload or {}, ensure_ascii=False),
                        json.dumps([f"Queued {job_type}: {title}"], ensure_ascii=False),
                    ),
                )
                jid = int(cur.lastrowid)
        finally:
            conn.close()
        job = self.get_job(jid)
        self._broadcast({"event": "job_update", "job": job})
        self._wake.set()
        return job  # type: ignore[return-value]

    def cancel(self, job_id: int) -> dict[str, Any] | None:
        self._cancel_ids.add(job_id)
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'cancelled', message = 'Cancelled by user', finished_at = datetime('now')
                    WHERE job_id = ? AND status IN ('queued', 'running')
                    """,
                    (job_id,),
                )
        finally:
            conn.close()
        job = self.get_job(job_id)
        if job:
            self._broadcast({"event": "job_update", "job": job})
        return job

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        return self._hydrate(row)

    def list_jobs(self, domain: str | None = None, limit: int = 40) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if domain:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE domain = ? ORDER BY job_id DESC LIMIT ?",
                    (domain, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM jobs ORDER BY job_id DESC LIMIT ?", (limit,)).fetchall()
        finally:
            conn.close()
        return [self._hydrate(r) for r in rows]

    @staticmethod
    def _hydrate(row: Any) -> dict[str, Any]:
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json", "{}"))
        d["logs"] = json.loads(d.pop("logs_json", "[]"))
        d["result"] = json.loads(d.pop("result_json", "{}"))
        return d

    def _update_progress(self, job_id: int, progress: float, message: str) -> None:
        if job_id in self._cancel_ids:
            raise InterruptedError("Job cancelled by user")
        conn = self._connect()
        try:
            row = conn.execute("SELECT logs_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            logs = json.loads(row["logs_json"]) if row else []
            ts = time.strftime("%H:%M:%S")
            logs.append(f"[{ts}] {message}")
            logs = logs[-60:]
            with conn:
                conn.execute(
                    "UPDATE jobs SET progress = ?, message = ?, logs_json = ? WHERE job_id = ?",
                    (round(max(0.0, min(1.0, progress)), 3), message, json.dumps(logs, ensure_ascii=False), job_id),
                )
        finally:
            conn.close()
        job = self.get_job(job_id)
        if job:
            self._broadcast({"event": "job_update", "job": job})

    def _claim_next_job(self) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY job_id ASC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            jid = int(row["job_id"])
            with conn:
                conn.execute(
                    "UPDATE jobs SET status = 'running', started_at = datetime('now'), message = 'Starting...' "
                    "WHERE job_id = ? AND status = 'queued'",
                    (jid,),
                )
            fresh = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (jid,)).fetchone()
            return self._hydrate(fresh) if fresh else None
        finally:
            conn.close()

    def _finish_job(
        self,
        job_id: int,
        status: str,
        message: str,
        result: dict[str, Any] | None = None,
        error: str = "",
    ) -> None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT logs_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            logs = json.loads(row["logs_json"]) if row else []
            ts = time.strftime("%H:%M:%S")
            logs.append(f"[{ts}] {status.upper()}: {message}")
            logs = logs[-60:]
            with conn:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, progress = ?, message = ?, logs_json = ?,
                        result_json = ?, error = ?, finished_at = datetime('now')
                    WHERE job_id = ?
                    """,
                    (
                        status,
                        1.0 if status == "done" else 0.0,
                        message,
                        json.dumps(logs, ensure_ascii=False),
                        json.dumps(result or {}, ensure_ascii=False),
                        error,
                        job_id,
                    ),
                )
        finally:
            conn.close()
        self._cancel_ids.discard(job_id)
        job = self.get_job(job_id)
        if job:
            self._broadcast({"event": "job_update", "job": job})

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            job = self._claim_next_job()
            if not job:
                self._wake.wait(timeout=1.5)
                self._wake.clear()
                continue
            jid = int(job["job_id"])
            jtype = job["job_type"]
            self._broadcast({"event": "job_update", "job": job})
            handler = self.handlers.get(jtype)
            if handler is None:
                self._finish_job(jid, "failed", f"Unknown job_type: {jtype}", error=f"No handler for {jtype}")
                continue
            try:
                res = handler(job["payload"], lambda prog, msg: self._update_progress(jid, prog, msg))
                self._finish_job(jid, "done", str(res.get("summary") or "Completed"), result=res)
            except InterruptedError:
                self._finish_job(jid, "cancelled", "Cancelled by user")
            except Exception as exc:
                self._finish_job(jid, "failed", f"Error: {exc}", error=str(exc))
