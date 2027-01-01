"""FastAPI Router + Standalone Server Factory for Rediscover Social (`/social` & `/api/social/*`).

Can run EITHER:
  1. Mounted inside the main Rediscover Explorer server (`http://127.0.0.1:8088/social`) sharing the LLM lane, OR
  2. Standalone on its own port (`rediscover social-serve --port 8089`) without disturbing `:8088`!
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import queue as _queue
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rediscover.core.jobs import JobManager
from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.social.extractor import (
    audit_actor_prosopography,
    build_signed_social_graph,
    extract_letter_social_graph,
    find_doppelganger_candidates,
    investigate_doppelganger_pair,
)
from rediscover.social.fetchers import (
    EPIDOC_ARCHIVES,
    ORACC_ARCHIVES,
    fetch_and_ingest_epidoc_archive,
    fetch_and_ingest_oracc_archive,
    ingest_genizah_personal_letters,
)
from rediscover.social.store import SocialStore

SOCIAL_STATIC_DIR = Path(__file__).parent / "static"


class SocialCustomLetterRequest(BaseModel):
    letter_id: str = ""
    archive: str = "custom_letters"
    language: str = "english"
    title: str
    sender_raw: str = ""
    recipient_raw: str = ""
    origin_place: str = ""
    dest_place: str = ""
    date_ce: int | None = None
    date_display: str = ""
    raw_text: str = ""
    english_text: str = ""
    auto_extract: bool = False
    model: str | None = None


class SocialExtractRequest(BaseModel):
    model: str | None = None


class SocialBatchExtractRequest(BaseModel):
    archive: str = "all"
    limit: int = 25
    model: str | None = None
    reextract: bool = False
    letter_ids: list[str] = []
    date_from: int | None = None
    date_to: int | None = None
    include_undated: bool = False


class SocialIngestArchiveRequest(BaseModel):
    archive: str = "cairo_genizah_letters"
    max_letters: int = 120
    topic_filter: str = ""
    skip_existing: bool = True


class SocialActorMergeRequest(BaseModel):
    keep_actor_id: int
    merge_actor_id: int


class SocialActorNoteRequest(BaseModel):
    note: str = ""


class SocialDoppelgangerPairRequest(BaseModel):
    actor_a_id: int
    actor_b_id: int
    model: str | None = None
    dismissed: bool = True


class SocialDoppelgangerBatchRequest(BaseModel):
    archive: str = "all"
    limit: int = 8
    min_score: float = 0.40
    model: str | None = None


def register_social_routes(
    app: FastAPI,
    *,
    social_db_path: Path | str = Path("data/social.db"),
    router_llm: LLMRouter | None = None,
    job_manager: JobManager | None = None,
    data_root: Path | str = Path("data"),
) -> tuple[SocialStore, JobManager]:
    """Mount `/social`, `/social-static`, `/api/social/*` and register social job handlers on `app`."""
    s_db = Path(social_db_path)
    d_root = Path(data_root)
    s_store = SocialStore(s_db)
    llm = router_llm or LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    jm = job_manager or JobManager(s_db)
    app.mount("/social-static", StaticFiles(directory=str(SOCIAL_STATIC_DIR)), name="social-static")

    def _job_social_ingest(payload: dict[str, Any], report) -> dict[str, Any]:
        arch = str(payload.get("archive") or "cairo_genizah_letters")
        max_l = int(payload.get("max_letters", 120))
        tfilter = str(payload.get("topic_filter") or "")
        skip_ex = bool(payload.get("skip_existing", True))
        local_store = SocialStore(s_db)
        try:
            lbl = "ALL" if max_l <= 0 else f"up to {max_l}"
            report(0.1, f"Ingesting {lbl} letters from {arch}...")
            if arch == "cairo_genizah_letters":
                res = ingest_genizah_personal_letters(
                    local_store,
                    pgp_dir=d_root / "corpora" / "pgp",
                    max_letters=max_l,
                    topic_filter=tfilter,
                    require_text=True,
                    skip_existing=skip_ex,
                )
            elif arch in EPIDOC_ARCHIVES:
                res = fetch_and_ingest_epidoc_archive(
                    local_store,
                    archive_key=arch,
                    repo_dir=d_root / "corpora" / "papyri_letters_repo",
                    max_letters=max_l if max_l > 0 else 120,
                )
            elif arch in ORACC_ARCHIVES:
                res = fetch_and_ingest_oracc_archive(
                    local_store,
                    archive_key=arch,
                    oracc_dir=d_root / "corpora" / "oracc",
                    max_letters=max_l,
                    fetch_english_limit=60,
                )
            else:
                raise ValueError(f"Unsupported archive: {arch}")
        finally:
            local_store.close()
        return {**res, "summary": f"Ingested {res.get('ingested', 0)} letters into {arch}"}

    def _job_social_extract_batch(payload: dict[str, Any], report) -> dict[str, Any]:
        arch = payload.get("archive") or "all"
        raw_limit = payload.get("limit", 25)
        limit = 10000 if raw_limit in (None, "", 0, "0", "all") else int(raw_limit)
        model = payload.get("model") or None
        reextract = bool(payload.get("reextract", False))
        explicit_ids = [str(x).strip() for x in (payload.get("letter_ids") or []) if str(x).strip()]
        local_store = SocialStore(s_db)
        try:
            if explicit_ids:
                targets = []
                for lid in explicit_ids:
                    det = local_store.get_letter_detail(lid)
                    if det:
                        targets.append(det)
            else:
                ext_filter = "" if reextract else "no"
                d_from = payload.get("date_from")
                d_to = payload.get("date_to")
                inc_und = bool(payload.get("include_undated", False))
                listed = local_store.list_letters(
                    archive=arch,
                    extracted=ext_filter,
                    date_from=int(d_from) if d_from is not None else None,
                    date_to=int(d_to) if d_to is not None else None,
                    include_undated=inc_und,
                    limit=limit,
                )
                targets = listed.get("items") or []
            total = len(targets)
            done = 0
            opinions_tot = 0
            inter_tot = 0
            errors = 0
            consec_errors = 0
            for idx, l in enumerate(targets, 1):
                lid = str(l["letter_id"])
                err_txt = f" · {errors} err" if errors else ""
                report((idx - 1) / max(1, total), f"[{idx}/{total}{err_txt}] Extracting social graph from {l['title']}...")
                try:
                    res = extract_letter_social_graph(local_store, llm, lid, model=model)
                    done += 1
                    opinions_tot += int(res.get("opinions_extracted", 0))
                    inter_tot += int(res.get("interactions_extracted", 0))
                    consec_errors = 0
                    report(idx / max(1, total), f"[{idx}/{total}] ✓ {l['title']} (+{res.get('interactions_extracted', 0)} edges, +{res.get('opinions_extracted', 0)} opinions)")
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    consec_errors += 1
                    report((idx - 1) / max(1, total), f"[{idx}/{total}] Skipped {lid}: {str(exc)[:110]}")
                    if consec_errors >= 5:
                        raise RuntimeError(f"Aborted after {consec_errors} consecutive errors (last: {exc})") from exc
        finally:
            local_store.close()
        if total == 0:
            return {"extracted": 0, "summary": f"No unextracted letters remaining in {arch}"}
        return {
            "extracted": done,
            "total": total,
            "interactions": inter_tot,
            "opinions": opinions_tot,
            "errors": errors,
            "summary": f"Extracted {done}/{total} letters ({inter_tot} edges, {opinions_tot} opinions/gossip)",
        }

    def _job_social_doppelganger_batch(payload: dict[str, Any], report) -> dict[str, Any]:
        arch = payload.get("archive") or "all"
        limit = int(payload.get("limit", 8))
        min_score = float(payload.get("min_score", 0.40))
        model = payload.get("model") or None
        local_store = SocialStore(s_db)
        try:
            scan = find_doppelganger_candidates(
                local_store,
                archive=None if arch == "all" else arch,
                min_score=min_score,
                limit=max(20, limit * 3),
                include_dismissed=False,
            )
            targets = [c for c in (scan.get("candidates") or []) if not c.get("audit")][:limit]
            total = len(targets)
            done = 0
            same_found = 0
            errors = 0
            for idx, c in enumerate(targets, 1):
                a = c["actor_a"]
                b = c["actor_b"]
                report((idx - 1) / max(1, total), f"[{idx}/{total}] Investigating {a['canonical_name']} ↔ {b['canonical_name']}...")
                try:
                    res = investigate_doppelganger_pair(local_store, llm, a["actor_id"], b["actor_id"], model=model)
                    done += 1
                    if res.get("verdict") in {"same_person", "likely_same"}:
                        same_found += 1
                    report(idx / max(1, total), f"[{idx}/{total}] ✓ {a['canonical_name']} ↔ {b['canonical_name']} → {res.get('verdict')}")
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    report((idx - 1) / max(1, total), f"[{idx}/{total}] Skipped pair: {str(exc)[:110]}")
        finally:
            local_store.close()
        if total == 0:
            return {"investigated": 0, "summary": f"No unaudited doppelgänger candidates remaining in {arch}"}
        return {
            "investigated": done,
            "same_found": same_found,
            "errors": errors,
            "summary": f"Investigated {done}/{total} suspect pairs ({same_found} likely same person)",
        }

    jm.register_handler("social_ingest", _job_social_ingest)
    jm.register_handler("social_extract_batch", _job_social_extract_batch)
    jm.register_handler("social_doppelganger_batch", _job_social_doppelganger_batch)

    api = app

    @api.get("/social")
    def social_index() -> FileResponse:
        return FileResponse(SOCIAL_STATIC_DIR / "social.html")

    @api.get("/api/social/stats")
    def api_social_stats(archive: str | None = Query(None)) -> dict[str, Any]:
        arch = None if archive in (None, "", "all") else archive
        return {
            **s_store.stats(archive=arch),
            "available_epidoc_archives": EPIDOC_ARCHIVES,
            "available_oracc_archives": ORACC_ARCHIVES,
        }

    @api.get("/api/social/models")
    def api_social_models() -> dict[str, Any]:
        try:
            downloaded = llm.list_downloaded_models()
            chat_models = [str(m["id"]) for m in downloaded if "embeddings" not in (m.get("labels") or [])]
            return {"online": True, "models": chat_models, "default_model": llm.pick_best_model("dossier") if chat_models else ""}
        except Exception as exc:
            return {"online": False, "models": [], "default_model": "", "error": str(exc)}

    @api.get("/api/social/timeline")
    def api_social_timeline(
        archive: str | None = Query(None),
        bins: int = Query(68, ge=12, le=120),
        extracted: str = Query(""),
        has_translation: str = Query(""),
        q: str = Query(""),
        date_from: int | None = Query(None),
        date_to: int | None = Query(None),
    ) -> dict[str, Any]:
        arch = None if archive in (None, "", "all") else archive
        return s_store.get_timeline_histogram(
            archive=arch,
            bins=bins,
            extracted=extracted,
            has_translation=has_translation,
            q=q,
            date_from=date_from,
            date_to=date_to,
        )

    @api.get("/api/social/graph")
    def api_social_graph(
        archive: str | None = Query(None),
        sign: str = Query(""),
        min_mentions: int = Query(1, ge=1, le=50),
        limit_nodes: int = Query(110, ge=10, le=300),
        date_from: int | None = Query(None),
        date_to: int | None = Query(None),
        include_undated: bool = Query(False),
    ) -> dict[str, Any]:
        arch = None if archive in (None, "", "all") else archive
        return build_signed_social_graph(
            s_store,
            archive=arch,
            sign_filter=sign,
            min_mentions=min_mentions,
            limit_nodes=limit_nodes,
            date_from=date_from,
            date_to=date_to,
            include_undated=include_undated,
        )

    @api.get("/api/social/letters")
    def api_social_letters(
        archive: str | None = Query(None),
        extracted: str = Query(""),
        has_translation: str = Query(""),
        q: str = Query(""),
        date_from: int | None = Query(None),
        date_to: int | None = Query(None),
        include_undated: bool = Query(False),
        limit: int = Query(80, ge=5, le=250),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        arch = None if archive in (None, "", "all") else archive
        return s_store.list_letters(
            archive=arch,
            extracted=extracted,
            has_translation=has_translation,
            q=q,
            date_from=date_from,
            date_to=date_to,
            include_undated=include_undated,
            limit=limit,
            offset=offset,
        )

    @api.get("/api/social/letters/{letter_id:path}")
    def api_social_letter_detail(letter_id: str) -> dict[str, Any]:
        det = s_store.get_letter_detail(letter_id)
        if not det:
            raise HTTPException(status_code=404, detail="Letter not found")
        return det

    @api.post("/api/social/letters/custom")
    def api_social_custom_letter(req: SocialCustomLetterRequest) -> dict[str, Any]:
        import time

        lid = (req.letter_id or "").strip() or f"custom:{int(time.time()*1000)}"
        s_store.upsert_letter(
            {
                "letter_id": lid,
                "archive": req.archive or "custom_letters",
                "language": req.language,
                "title": req.title,
                "sender_raw": req.sender_raw,
                "recipient_raw": req.recipient_raw,
                "origin_place": req.origin_place,
                "dest_place": req.dest_place,
                "date_ce": req.date_ce,
                "date_display": req.date_display or (f"{req.date_ce} CE" if req.date_ce is not None else "custom"),
                "raw_text": req.raw_text,
                "english_text": req.english_text,
            }
        )
        if req.auto_extract:
            return extract_letter_social_graph(s_store, llm, lid, model=req.model)
        return {"letter_id": lid, "letter": s_store.get_letter_detail(lid)}

    @api.post("/api/social/letters/{letter_id:path}/extract")
    def api_social_extract_letter(letter_id: str, req: SocialExtractRequest) -> dict[str, Any]:
        try:
            return extract_letter_social_graph(s_store, llm, letter_id, model=req.model)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Social extraction failed: {exc}") from exc

    @api.get("/api/social/opinions")
    def api_social_opinions(
        archive: str | None = Query(None),
        stance: str = Query(""),
        topic: str = Query(""),
        gossip_only: bool = Query(False),
        q: str = Query(""),
        limit: int = Query(120, ge=5, le=300),
    ) -> dict[str, Any]:
        arch = None if archive in (None, "", "all") else archive
        items = s_store.list_opinions(archive=arch, stance=stance, topic=topic, gossip_only=gossip_only, q=q, limit=limit)
        return {"count": len(items), "items": items}

    @api.get("/api/social/actors")
    def api_social_actors(
        archive: str | None = Query(None),
        q: str = Query(""),
        sort: str = Query("mentions"),
        limit: int = Query(120, ge=5, le=300),
    ) -> dict[str, Any]:
        arch = None if archive in (None, "", "all") else archive
        items = s_store.list_actors(archive=arch, q=q, sort=sort, limit=limit)
        return {"count": len(items), "items": items}

    @api.get("/api/social/actors/{actor_id}")
    def api_social_actor_detail(actor_id: int) -> dict[str, Any]:
        det = s_store.get_actor_detail(actor_id)
        if not det:
            raise HTTPException(status_code=404, detail="Actor not found")
        return det

    @api.post("/api/social/actors/{actor_id}/skeptic")
    def api_social_actor_skeptic(actor_id: int, req: SocialExtractRequest) -> dict[str, Any]:
        try:
            return audit_actor_prosopography(s_store, llm, actor_id, model=req.model)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Prosopography Skeptic failed: {exc}") from exc

    @api.post("/api/social/actors/{actor_id}/note")
    def api_social_actor_note(actor_id: int, req: SocialActorNoteRequest) -> dict[str, Any]:
        return s_store.save_actor_note(actor_id, req.note)

    @api.post("/api/social/actors/merge")
    def api_social_actor_merge(req: SocialActorMergeRequest) -> dict[str, Any]:
        try:
            return s_store.merge_actors(req.keep_actor_id, req.merge_actor_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/social/doppelgangers")
    def api_social_doppelgangers(
        archive: str | None = Query(None),
        min_score: float = Query(0.36, ge=0.1, le=0.95),
        limit: int = Query(50, ge=5, le=150),
        include_dismissed: bool = Query(False),
    ) -> dict[str, Any]:
        arch = None if archive in (None, "", "all") else archive
        return find_doppelganger_candidates(
            s_store,
            archive=arch,
            min_score=min_score,
            limit=limit,
            include_dismissed=include_dismissed,
        )

    @api.post("/api/social/doppelgangers/investigate")
    def api_social_doppelganger_investigate(req: SocialDoppelgangerPairRequest) -> dict[str, Any]:
        try:
            return investigate_doppelganger_pair(s_store, llm, req.actor_a_id, req.actor_b_id, model=req.model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Doppelgänger investigation failed: {exc}") from exc

    @api.post("/api/social/doppelgangers/dismiss")
    def api_social_doppelganger_dismiss(req: SocialDoppelgangerPairRequest) -> dict[str, Any]:
        try:
            return s_store.dismiss_doppelganger_pair(req.actor_a_id, req.actor_b_id, dismissed=req.dismissed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/social/doppelgangers/investigate-batch")
    def api_social_doppelganger_batch(req: SocialDoppelgangerBatchRequest) -> dict[str, Any]:
        return jm.enqueue(
            job_type="social_doppelganger_batch",
            title=f"Doppelgänger Investigation: top {req.limit} pairs ({req.archive}{(' · ' + req.model) if req.model else ''})",
            payload={"archive": req.archive, "limit": req.limit, "min_score": req.min_score, "model": req.model},
            domain=req.archive,
        )

    @api.post("/api/social/ingest")
    def api_social_ingest(req: SocialIngestArchiveRequest) -> dict[str, Any]:
        lbl = "ALL" if req.max_letters <= 0 else f"max {req.max_letters}"
        return jm.enqueue(
            job_type="social_ingest",
            title=f"Ingest Letters: {req.archive} ({lbl})",
            payload={
                "archive": req.archive,
                "max_letters": req.max_letters,
                "topic_filter": req.topic_filter,
                "skip_existing": req.skip_existing,
            },
            domain=req.archive,
        )

    @api.post("/api/social/extract-batch")
    def api_social_extract_batch(req: SocialBatchExtractRequest) -> dict[str, Any]:
        explicit = [str(x).strip() for x in (req.letter_ids or []) if str(x).strip()]
        if explicit:
            lbl = f"{len(explicit)} selected" if len(explicit) > 1 else explicit[0]
            title = f"Social Extract: {lbl}{(' · ' + req.model) if req.model else ''}"
        else:
            lbl = "ALL" if req.limit <= 0 else str(req.limit)
            period_lbl = ""
            if req.date_from is not None or req.date_to is not None:
                p_lo = str(req.date_from) if req.date_from is not None else "…"
                p_hi = str(req.date_to) if req.date_to is not None else "…"
                period_lbl = f" · {p_lo}..{p_hi}"
            title = f"Social Graph Extract: {lbl} letters ({req.archive}{period_lbl}{(' · ' + req.model) if req.model else ''})"
        return jm.enqueue(
            job_type="social_extract_batch",
            title=title,
            payload={
                "archive": req.archive,
                "limit": req.limit,
                "model": req.model,
                "reextract": req.reextract,
                "letter_ids": explicit,
                "date_from": req.date_from,
                "date_to": req.date_to,
                "include_undated": req.include_undated,
            },
            domain=req.archive,
        )

    @api.get("/api/social/jobs")
    def api_social_jobs(limit: int = Query(30, ge=1, le=100)) -> list[dict[str, Any]]:
        all_jobs = jm.list_jobs(limit=limit * 2)
        return [j for j in all_jobs if str(j.get("job_type", "")).startswith("social_")][:limit]

    @api.post("/api/social/jobs/{job_id}/pause")
    def api_social_job_pause(job_id: int) -> dict[str, Any]:
        job = jm.pause(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @api.post("/api/social/jobs/{job_id}/resume")
    def api_social_job_resume(job_id: int) -> dict[str, Any]:
        job = jm.resume(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @api.post("/api/social/jobs/{job_id}/cancel")
    def api_social_job_cancel(job_id: int) -> dict[str, Any]:
        job = jm.cancel(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    return s_store, jm


def create_social_app(
    social_db_path: Path | str = Path("data/social.db"),
    lemonade_url: str = DEFAULT_LEMONADE_URL,
    data_root: Path | str = Path("data"),
) -> FastAPI:
    """Create a standalone FastAPI app for Rediscover Social (e.g. port 8089, zero interference with :8088!)."""
    llm = LLMRouter(lemonade_url=lemonade_url)
    s_store_box: list[SocialStore] = []
    jm_box: list[JobManager] = []

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if jm_box:
            jm_box[0].start()
        try:
            yield
        finally:
            if jm_box:
                jm_box[0].stop()
            if s_store_box:
                s_store_box[0].close()

    app = FastAPI(title="Rediscover Social — Ancient Inbox & Signed Social Graph", lifespan=lifespan)
    s_store, jm = register_social_routes(
        app,
        social_db_path=social_db_path,
        router_llm=llm,
        job_manager=None,
        data_root=data_root,
    )
    s_store_box.append(s_store)
    jm_box.append(jm)

    @app.get("/")
    def root_redirect() -> FileResponse:
        return FileResponse(SOCIAL_STATIC_DIR / "social.html")

    @app.get("/api/social/jobs/stream")
    def api_social_jobs_stream() -> StreamingResponse:
        def _gen():
            q = jm.subscribe()
            try:
                init_jobs = [j for j in jm.list_jobs(limit=40) if str(j.get("job_type", "")).startswith("social_")][:25]
                yield f"data: {json.dumps({'event': 'connected', 'jobs': init_jobs})}\n\n"
                while True:
                    try:
                        evt = q.get(timeout=15.0)
                        yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    except _queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                jm.unsubscribe(q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app
