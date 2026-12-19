"""FastAPI backend for the Rediscover Multi-Domain Network, OCR Crop, RTL Concordance & Dossier Explorer."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import queue as _queue
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rediscover.core.cross_lingual import (
    find_cross_lingual_for_cluster,
    get_cross_lingual_bridges_cached,
)
from rediscover.core.disciplines import (
    analyze_cross_discipline_transfer,
    get_cross_discipline_bridges,
    get_discipline_summary,
    list_disciplines,
)
from rediscover.core.synonyms import explicit_synonym_summary, list_explicit_synonyms
from rediscover.core.witnesses import compare_witnesses
from rediscover.core.xling_eval import evaluate_cross_lingual, write_eval_report
from rediscover.core.memory import (
    build_daily_five,
    compare_two_clusters,
    compute_batch_staleness,
    compute_cluster_staleness,
    compute_session_digest,
    render_markdown_card,
)
from rediscover.core.authors import build_author_citation_network, get_author_profile
from rediscover.core.manuscripts import (
    find_cooccurring_unknown_hotspots,
    get_manuscript_reader_page,
    get_manuscript_workbench,
    list_manuscript_catalog,
    list_manuscript_progress,
    render_bilingual_manuscript_markdown,
)
from rediscover.core.sifter import classify_scan_with_vision, get_sifter_deck
from rediscover.core.exporter import export_fair_release
from rediscover.core.jobs import JobManager
from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.core.llm.dossier import analyze_cluster, extract_recipe_card, translate_passage
from rediscover.core.pharmacology import compute_pharmacology_matrix
from rediscover.core.procedures import (
    PROCEDURE_CATEGORIES,
    analyze_procedure_family_evolution,
    build_procedure_index,
    critique_procedure_family_evolution,
    extract_structured_procedures,
)
from rediscover.core.quality import audit_corpus_ocr_quality
from rediscover.core.recipes import (
    compare_recipes_with_llm,
    discover_synonyms_and_substitutes,
    extract_recipe_diff,
    get_cross_dataset_bridges,
)
from rediscover.core.researcher import (
    execute_research_plan,
    list_research_reports,
    propose_research_plan,
)
from rediscover.core.semantic_search import semantic_search_corpus
from rediscover.core.spatiotemporal import compute_spatiotemporal_map
from rediscover.core.static_site import publish_static_showcase
from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.dictionaries import OfficialDictionaryIndex
from rediscover.domains.classical_etymons import lookup_classical_etymons
from rediscover.domains.syriac.corpus import SyriacEtymonIndex
from rediscover.ocr.adapters.kraken_wsl import (
    list_kraken_models,
    resolve_kraken_model,
)
from rediscover.ocr.iiif import (
    fetch_iiif_folios,
    resolve_iiif_manifest,
    search_wellcome_manuscripts,
)
from rediscover.ocr.router import HybridOcrRouter, crop_image_bbox, render_folio_with_highlight

STATIC_DIR = Path(__file__).parent / "static"


class AnalyzeRequest(BaseModel):
    model: str | None = None
    provider: str = "lemonade"
    include_embeddings: bool = True


class TranslateRequest(BaseModel):
    arabic_text: str
    target_term: str | None = None
    model: str | None = None
    provider: str = "lemonade"
    passage_id: int | None = None
    cluster_id: int | None = None
    occ_id: int | None = None
    domain: str = "arabic_premodern"
    exclude_cluster_id: int | None = None


class FlagRequest(BaseModel):
    domain: str = "arabic_premodern"
    target_type: str  # passage | cluster | document
    target_key: str
    status: str = "broken_ocr"  # broken_ocr | needs_reocr | verified_clean
    note: str = ""
    snippet: str = ""


class EnqueueJobRequest(BaseModel):
    domain: str = "arabic_premodern"
    job_type: str  # dict_sync | analyze_batch | fetch_iiif | ocr_kraken | research_plan | fair_export
    title: str
    payload: dict[str, Any] = {}


class ResearchRunRequest(BaseModel):
    domain: str = "arabic_premodern"
    plan: dict[str, Any] | None = None
    max_targets: int = 6
    strategy: str = "balanced"
    doc_id: str | None = None
    model: str | None = None
    run_llm: bool = True


class FairExportRequest(BaseModel):
    domain: str = "arabic_premodern"
    version: str = "0.1.0"
    max_tei_entries: int = 500
    out_subdir: str | None = None


class VerifyDossierRequest(BaseModel):
    english_gloss: str
    category: str | None = None
    is_mystery: bool | None = None
    curator_note: str = ""
    human_verified: bool = True


class BookmarkRequest(BaseModel):
    domain: str = "arabic_premodern"
    collection_name: str = "Favorites"
    variant_key: str
    canonical_form: str = ""
    romanized: str = ""
    note: str = ""


class TriageReviewRequest(BaseModel):
    domain: str = "arabic_premodern"
    variant_key: str
    verdict: str  # real_discovery | known_term | ocr_noise | homograph
    canonical_form: str = ""
    romanized: str = ""
    note: str = ""


class RecipeCardRequest(BaseModel):
    arabic_text: str
    target_term: str | None = None
    model: str | None = None
    domain: str = "arabic_premodern"
    passage_id: int | None = None


class NoteRequest(BaseModel):
    note: str = ""


class ActivityEventRequest(BaseModel):
    domain: str = "arabic_premodern"
    variant_key: str
    event_type: str = "viewed"
    canonical_form: str = ""
    romanized: str = ""
    detail: str = ""


class VisionOcrPreviewRequest(BaseModel):
    image_url: str = ""
    local_path: str = ""
    model: str | None = None
    language_hint: str = "premodern Arabic or Judaeo-Arabic manuscript"
    auto_rotate: bool = True
    dual_view: bool = True
    hail_mary: bool = True
    force_rotation_deg: int | None = None
    metadata_hint: dict[str, Any] = {}


class LacunaRestoreRequest(BaseModel):
    text: str = ""
    left_context: str = ""
    visible_prefix: str = ""
    visible_suffix: str = ""
    right_context: str = ""
    verso_text: str = ""
    script: str = "auto"
    region: str = ""
    date_ce: int | None = None
    genre: str = ""
    min_missing_chars: int = 1
    max_missing_chars: int = 10
    top_k: int = 4


class FragmentClusterRequest(BaseModel):
    local_paths: list[str] = []
    pool_filter: str = "all"  # all | medical_recipes | known_joins | same_box | unclassified
    similarity_threshold: float = 0.72
    top_joins: int = 25


class FragmentBatchFetchRequest(BaseModel):
    preset: str = "medical_recipes"  # medical_recipes | known_joins | same_box | unclassified
    box_prefix: str = "T-S Ar.39"
    count: int = 20
    max_pages_per_frag: int = 1


class BaseTextMatchRequest(BaseModel):
    text: str = ""
    fragments: dict[str, str] = {}
    domain: str = "arabic_premodern"
    top_k: int = 5
    max_seq_gap: int = 1


class TranslateDocPassageRequest(BaseModel):
    doc_id: str
    seq_idx: int
    model: str | None = None


class ScanClassifyRequest(BaseModel):
    scan_id: str
    verdict: str  # medical_recipe | drug_list | interesting_mystery | non_medical | damaged_unreadable
    source: str = "pgp_genizah"
    title: str = ""
    shelfmark: str = ""
    manifest_url: str = ""
    languages: str = ""
    orig_type: str = ""
    script_guess: str = ""
    ai_category: str = ""
    ai_summary: str = ""
    ai_model: str = ""
    note: str = ""
    queued_for_ocr: bool = False


class ScanAiTagRequest(BaseModel):
    image_url: str
    model: str | None = None
    auto_rotate: bool = True
    dual_view: bool = True
    metadata_hint: dict[str, Any] = {}


class ProcedureCurateRequest(BaseModel):
    domain: str = "arabic_premodern"
    proc_id: str
    verdict: str  # verified_recipe | key_variant | cross_craft_gem | unrelated_lump | false_positive
    doc_id: str = ""
    seq_idx: int = 0
    custom_category: str = ""
    title: str = ""
    note: str = ""


class ProcedureFamilyAnalyzeRequest(BaseModel):
    domain: str = "arabic_premodern"
    model: str | None = None
    include_skeptic: bool = True


class ProcedureExtractLLMRequest(BaseModel):
    domain: str = "arabic_premodern"
    lens: str = "general_research"
    text: str = ""
    doc_id: str = ""
    doc_title: str = ""
    seq_idx: int = 0
    passage_id: int | None = None
    model: str | None = None
    persist: bool = True


class AgentRunRequest(BaseModel):
    domain: str = "arabic_premodern"
    lens: str = "general_research"
    playbook: str = "mystery_lexicon"
    custom_instructions: str = ""
    goal: str = (
        "Investigate top clean dictionary-unmatched terms, protocols, or corpus gaps, "
        "rule out false positives, and identify corroborating primary manuscripts."
    )
    max_steps: int = 8
    allow_fetch: bool = False
    enable_skeptic: bool = True
    min_free_gb: float = 20.0
    max_scan_cache_gb: float = 10.0
    max_fetches: int = 3
    model: str | None = None


class CustomFolderImportRequest(BaseModel):
    source_path: str
    domain: str = ""
    title: str = ""
    language_profile: str = "multilingual_unicode"
    default_lens: str = "general_research"
    default_discipline: str = ""
    min_docs: int = 2
    reset_domain: bool = True


class CustomTextsImportRequest(BaseModel):
    domain: str = "custom_collection"
    title: str = ""
    language_profile: str = "multilingual_unicode"
    default_lens: str = "general_research"
    default_discipline: str = ""
    min_docs: int = 1
    reset_domain: bool = True
    items: list[dict[str, Any]]


class HypothesisStatusRequest(BaseModel):
    status: str  # open | supported | refuted | needs_expert
    note: str = ""
    human_verified: bool = True


def create_app(
    db_path: Path | str = Path("data/rediscover.db"),
    domain: str = "arabic_premodern",
    lemonade_url: str = DEFAULT_LEMONADE_URL,
) -> FastAPI:
    db_p = Path(db_path)
    data_root = db_p.parent
    store = RediscoverStore(db_p)
    router = LLMRouter(lemonade_url=lemonade_url)
    syriac_index = SyriacEtymonIndex(data_root / "vocabs" / "syriac_etymons.json")
    dict_index = OfficialDictionaryIndex(data_root / "vocabs" / "official_dictionaries.json")
    audit_db_path = data_root / "vocabs" / "lexicon_audit.sqlite"
    reports_dir = data_root / "research_reports"
    exports_dir = data_root / "exports"

    _dict_index_cache: dict[str, Any] = {"arabic_premodern": dict_index}

    def _dict_index_for(dom: str) -> Any:
        cached = _dict_index_cache.get(dom)
        if cached is not None:
            return cached
        if dom in {"greek_ancient", "latin_medieval"}:
            from rediscover.domains.classical_dictionaries import ClassicalDictionaryIndex

            fname = "official_dict_greek.json" if dom == "greek_ancient" else "official_dict_latin.json"
            idx = ClassicalDictionaryIndex(data_root / "vocabs" / fname, domain=dom)
            _dict_index_cache[dom] = idx
            return idx
        if dom == "sanskrit_ayurveda":
            from rediscover.domains.sanskrit_ayurveda.dictionaries import SanskritDictionaryIndex

            idx = SanskritDictionaryIndex(data_root / "vocabs" / "official_dict_sanskrit.json")
            _dict_index_cache[dom] = idx
            return idx
        return dict_index

    def _job_dict_sync(payload: dict[str, Any], report) -> dict[str, Any]:
        dom = payload.get("domain", domain)
        didx = _dict_index_for(dom)
        report(0.15, f"Loading official dictionaries index for {dom}...")
        if not didx.stats().get("loaded"):
            raise RuntimeError(f"Official dictionary index for {dom} not built yet (run 'rediscover fetch-dicts' / 'fetch-classical-dicts')")
        report(0.45, f"Cross-checking clusters in '{dom}' against official dictionaries...")
        s_local = RediscoverStore(db_p)
        try:
            counts = s_local.sync_dictionary_statuses(didx, domain=dom)
        finally:
            s_local.close()
        return {"counts": counts, "summary": f"Dictionary sync complete: {counts}"}

    def _job_analyze_batch(payload: dict[str, Any], report) -> dict[str, Any]:
        dom = payload.get("domain", domain)
        cids = [int(x) for x in (payload.get("cluster_ids") or [])]
        model = payload.get("model") or None
        s_local = RediscoverStore(db_p)
        targets_meta: dict[int, tuple[str, str]] = {}
        try:
            if not cids:
                # Auto-pick unanalyzed clusters (limit <= 0 or None => ALL remaining!)
                raw_limit = payload.get("limit", 8)
                limit = None if raw_limit in (None, "", 0, "0", "all") else int(raw_limit)
                dstat = payload.get("dict_status") or None
                rows = s_local.select_clusters_for_auto_batch(
                    mode="unanalyzed",
                    domain=dom,
                    dict_status=dstat,
                    exclude_near_known=True,
                    limit=limit,
                )
                cids = [int(r["cluster_id"]) for r in rows]
                targets_meta = {int(r["cluster_id"]): (str(r["romanized"]), str(r["domain"])) for r in rows}
            done = 0
            errors = 0
            consec_errors = 0
            total = len(cids)
            model_tag = f" on {model}" if model else " on Lemonade"
            for idx, cid in enumerate(cids, 1):
                rom, cdom = targets_meta.get(cid, (f"#{cid}", str(dom)))
                err_txt = f" · {errors} err" if errors else ""
                report((idx - 1) / max(1, total), f"[{idx}/{total}{err_txt}] Analyzing {rom} ({cdom}){model_tag}...")
                try:
                    analyze_cluster(store=s_local, router=router, cluster_id=cid, model=model, include_embeddings=False)
                    done += 1
                    consec_errors = 0
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    consec_errors += 1
                    report((idx - 1) / max(1, total), f"[{idx}/{total}] Skipped {rom} (#{cid}): {str(exc)[:120]}")
                    if consec_errors >= 5:
                        raise RuntimeError(f"Aborted after {consec_errors} consecutive errors (last: {exc})") from exc
        finally:
            s_local.close()
        if total == 0:
            label = f" {payload.get('dict_status')}" if payload.get("dict_status") else ""
            return {"analyzed": 0, "errors": 0, "summary": f"No remaining unanalyzed{label} clusters in {dom}"}
        err_suffix = f" ({errors} skipped on error)" if errors else ""
        return {
            "analyzed": done,
            "errors": errors,
            "total": total,
            "summary": f"Analyzed {done}/{total} clusters in {dom}{model_tag}{err_suffix}",
        }

    def _job_reanalyze_stale(payload: dict[str, Any], report) -> dict[str, Any]:
        dom = payload.get("domain") or None
        raw_limit = payload.get("limit", 5)
        limit = None if raw_limit in (None, "", 0, "0", "all") else int(raw_limit)
        model = payload.get("model") or None
        s_local = RediscoverStore(db_p)
        try:
            stale = compute_batch_staleness(s_local, domain=dom, limit=limit)
            targets = stale.get("items") or []
            evolved = 0
            unchanged = 0
            errors = 0
            consec_errors = 0
            total = len(targets)
            for idx, item in enumerate(targets, 1):
                cid = int(item["cluster_id"])
                err_txt = f" · {errors} err" if errors else ""
                report(
                    (idx - 1) / max(1, total),
                    f"[{idx}/{total}{err_txt}] Re-analyzing {item['romanized']} ({', '.join(item['reasons'][:2])})...",
                )
                try:
                    res = analyze_cluster(
                        store=s_local,
                        router=router,
                        cluster_id=cid,
                        model=model,
                        include_embeddings=False,
                        judge_evolution=True,
                    )
                    ev = res.get("evolution") or {}
                    if ev.get("archived_old"):
                        evolved += 1
                    else:
                        unchanged += 1
                    consec_errors = 0
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    consec_errors += 1
                    report((idx - 1) / max(1, total), f"[{idx}/{total}] Skipped {item['romanized']}: {str(exc)[:120]}")
                    if consec_errors >= 5:
                        raise RuntimeError(f"Aborted after {consec_errors} consecutive errors (last: {exc})") from exc
        finally:
            s_local.close()
        if total == 0:
            return {
                "reanalyzed": 0,
                "evolved": 0,
                "rephrasing_discarded": 0,
                "errors": 0,
                "summary": f"No stale dossiers with new evidence in {dom or 'all domains'}",
            }
        err_suffix = f", {errors} errors" if errors else ""
        return {
            "reanalyzed": evolved + unchanged,
            "evolved": evolved,
            "rephrasing_discarded": unchanged,
            "errors": errors,
            "summary": f"Re-analyzed {evolved + unchanged}/{total} stale dossiers: {evolved} evolved (old kept), {unchanged} unchanged phrasing{err_suffix}",
        }

    def _job_reanalyze_cohort(payload: dict[str, Any], report) -> dict[str, Any]:
        """Full-auto re-research of an analyzed cohort (mysteries, unattested, low confidence, etc.) with a chosen model."""
        dom = payload.get("domain") or None
        scope = str(payload.get("scope") or "mysteries")
        model = payload.get("model") or None
        only_diff = bool(payload.get("only_different_model", True))
        skip_verified = bool(payload.get("skip_human_verified", True))
        raw_limit = payload.get("limit", 0)
        limit = None if raw_limit in (None, "", 0, "0", "all") else int(raw_limit)
        s_local = RediscoverStore(db_p)
        try:
            targets = s_local.select_clusters_for_auto_batch(
                mode="reanalyze_cohort",
                domain=dom,
                scope=scope,
                target_model=model,
                only_different_model=only_diff,
                skip_human_verified=skip_verified,
                exclude_near_known=True,
                limit=limit,
            )
            evolved = 0
            unchanged = 0
            errors = 0
            consec_errors = 0
            total = len(targets)
            model_tag = model or "default Lemonade model"
            for idx, item in enumerate(targets, 1):
                cid = int(item["cluster_id"])
                prev_m = item.get("model_used") or "unknown"
                err_txt = f" · {errors} err" if errors else ""
                report(
                    (idx - 1) / max(1, total),
                    f"[{idx}/{total}{err_txt}] Re-researching {item['romanized']} ({item['domain']} · {prev_m} → {model_tag})...",
                )
                try:
                    res = analyze_cluster(
                        store=s_local,
                        router=router,
                        cluster_id=cid,
                        model=model,
                        include_embeddings=False,
                        judge_evolution=True,
                    )
                    ev = res.get("evolution") or {}
                    if ev.get("archived_old"):
                        evolved += 1
                    else:
                        unchanged += 1
                    consec_errors = 0
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    consec_errors += 1
                    report((idx - 1) / max(1, total), f"[{idx}/{total}] Skipped {item['romanized']}: {str(exc)[:120]}")
                    if consec_errors >= 5:
                        raise RuntimeError(f"Aborted after {consec_errors} consecutive errors (last: {exc})") from exc
        finally:
            s_local.close()
        if total == 0:
            return {
                "reanalyzed": 0,
                "evolved": 0,
                "rephrasing_discarded": 0,
                "errors": 0,
                "summary": f"No matching '{scope}' dossiers to re-research in {dom or 'all domains'} (already on {model_tag} or none exist)",
            }
        err_suffix = f", {errors} errors" if errors else ""
        return {
            "reanalyzed": evolved + unchanged,
            "evolved": evolved,
            "rephrasing_discarded": unchanged,
            "errors": errors,
            "scope": scope,
            "model": model_tag,
            "summary": f"Re-researched {evolved + unchanged}/{total} '{scope}' dossiers with {model_tag}: {evolved} evolved, {unchanged} unchanged{err_suffix}",
        }

    def _job_lexicon_audit(payload: dict[str, Any], report) -> dict[str, Any]:
        """Run resumable multi-tier lexicon audit & sense-shift comparison in the live SSE queue."""
        from rediscover.core.lexicon_audit import (
            ALL_DOMAINS,
            generate_lexicon_audit_report,
            run_tier0_local_recheck,
            run_tier1_embedding_prefilter,
            run_tier2_batched_llm_audit,
            run_tier3_web_lookup,
        )

        raw_dom = str(payload.get("domain") or "all").strip()
        doms = ALL_DOMAINS if raw_dom in ("", "all", "__all__") else (raw_dom,)
        run_t0 = bool(payload.get("run_tier0", not audit_db_path.exists()))
        run_t1 = bool(payload.get("run_tier1_embed", False))
        run_t2 = bool(payload.get("run_tier2_llm", True))
        run_t3 = bool(payload.get("run_tier3_web", False))
        batch_size = max(2, min(16, int(payload.get("batch_size", 6) or 6)))
        max_items = max(1, int(payload.get("max_items_per_domain", 60) or 60))
        model = payload.get("model") or None
        provider = str(payload.get("provider") or "lemonade")

        res_all: dict[str, Any] = {}
        if run_t0:
            report(0.05, f"Tier 0: Local multi-sense recheck ({', '.join(doms)})...")
            res_all["tier0"] = run_tier0_local_recheck(
                db_p, audit_db_path, vocabs_dir=data_root / "vocabs", domains=doms
            )
        if run_t3:
            report(0.15, f"Tier 3: Batched Wiktionary lookup ({', '.join(doms)})...")
            res_all["tier3"] = run_tier3_web_lookup(
                audit_db_path, domains=doms, limit_per_domain=int(payload.get("max_web_per_domain", 200) or 200)
            )
        if run_t1:
            report(0.25, f"Tier 1: Local embedding similarity pre-filter ({', '.join(doms)})...")
            res_all["tier1"] = run_tier1_embedding_prefilter(audit_db_path, router=router, domains=doms)
        if run_t2:
            def _t2_prog(frac: float, msg: str) -> None:
                report(0.3 + 0.65 * max(0.0, min(1.0, frac)), msg)

            res_all["tier2"] = run_tier2_batched_llm_audit(
                audit_db_path,
                router=router,
                domains=doms,
                batch_size=batch_size,
                max_items_per_domain=max_items,
                provider=provider,
                model=model,
                progress_cb=_t2_prog,
            )

        rep = generate_lexicon_audit_report(audit_db_path, output_md_path=reports_dir / "lexicon_audit_report.md")
        res_all["report_path"] = rep["report_path"]

        # Build concise human-readable summary
        t2_doms = (res_all.get("tier2") or {}).get("domains") or {}
        tot_v: dict[str, int] = {}
        for d_info in t2_doms.values():
            for k, v in (d_info.get("verdicts") or {}).items():
                tot_v[k] = tot_v.get(k, 0) + int(v)
        parts = [f"{k}={v}" for k, v in sorted(tot_v.items())]
        res_all["summary"] = (
            f"Lexicon audit complete ({raw_dom} · {model or 'default'}): "
            + (", ".join(parts) if parts else "Tier 0/report refreshed")
        )
        return res_all

    def _job_reanalyze_dossier_errors(payload: dict[str, Any], report) -> dict[str, Any]:
        """Re-analyze dossiers flagged as `known_dossier_error` in lexicon_audit.sqlite."""
        from rediscover.core.lexicon_audit import list_cluster_ids_by_audit_verdict, open_audit_db

        raw_dom = str(payload.get("domain") or "all").strip()
        dom_arg = None if raw_dom in ("", "all", "__all__") else raw_dom
        model = payload.get("model") or None
        limit = int(payload.get("limit", 100) or 100)
        cids = list_cluster_ids_by_audit_verdict(audit_db_path, verdict="known_dossier_error", domain=dom_arg, limit=limit)
        if not cids:
            return {"reanalyzed": 0, "summary": f"No flagged dossier errors to refresh in {raw_dom}"}

        s_local = RediscoverStore(db_p)
        evolved = 0
        unchanged = 0
        errors = 0
        refreshed_ids: list[int] = []
        try:
            total = len(cids)
            for idx, cid in enumerate(cids, 1):
                detail = s_local.cluster_detail(cid)
                label = detail["romanized"] if detail else f"#{cid}"
                report((idx - 1) / max(1, total), f"[{idx}/{total}] Refreshing flagged dossier {label} with updated dictionary context...")
                try:
                    res = analyze_cluster(
                        store=s_local,
                        router=router,
                        cluster_id=cid,
                        model=model,
                        include_embeddings=False,
                        judge_evolution=True,
                    )
                    ev = res.get("evolution") or {}
                    if ev.get("archived_old"):
                        evolved += 1
                    else:
                        unchanged += 1
                    refreshed_ids.append(cid)
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    report((idx - 1) / max(1, total), f"[{idx}/{total}] Skipped {label}: {str(exc)[:100]}")
        finally:
            s_local.close()

        # Reset refreshed cluster audit rows to pending so they can be re-verified after correction
        if refreshed_ids:
            aud = open_audit_db(audit_db_path)
            try:
                with aud:
                    aud.executemany(
                        "UPDATE lexicon_audits SET semantic_verdict = 'pending', audit_tier = 'refreshed_needs_recheck', updated_at = datetime('now') WHERE cluster_id = ?",
                        [(cid,) for cid in refreshed_ids],
                    )
            finally:
                aud.close()
        return {
            "reanalyzed": len(refreshed_ids),
            "evolved": evolved,
            "unchanged": unchanged,
            "errors": errors,
            "summary": f"Refreshed {len(refreshed_ids)}/{len(cids)} flagged dossier errors ({evolved} evolved, {unchanged} unchanged, {errors} errors)",
        }

    def _job_online_dict_batch(payload: dict[str, Any], report) -> dict[str, Any]:
        """Batch-check locally unmatched clusters against free online dictionaries (cached, zero GPU)."""
        from rediscover.core.lexicon_audit import ALL_DOMAINS, run_batch_online_lookup

        raw_dom = str(payload.get("domain") or "all").strip()
        doms = ALL_DOMAINS if raw_dom in ("", "all", "__all__") else (raw_dom,)
        limit_per = max(1, min(1000, int(payload.get("limit_per_domain", 50) or 50)))
        only_unchecked = bool(payload.get("only_unchecked", True))
        return run_batch_online_lookup(
            rediscover_db_path=db_p,
            audit_db_path=audit_db_path,
            domains=doms,
            limit_per_domain=limit_per,
            only_unchecked=only_unchecked,
            delay_s=0.15,
            progress_cb=report,
        )

    def _job_translate_manuscript(payload: dict[str, Any], report) -> dict[str, Any]:
        """Translate a manuscript in chunks (or in full) and persist every passage to the Curation Vault."""
        doc_id = str(payload.get("doc_id") or "").strip()
        if not doc_id:
            raise ValueError("doc_id is required")
        model = payload.get("model") or None
        start_seq = int(payload.get("start_seq", 0))
        max_chunks = int(payload.get("max_chunks", 0))  # 0 => all remaining
        overwrite = bool(payload.get("overwrite", False))

        s_local = RediscoverStore(db_p)
        try:
            drow = s_local.conn.execute("SELECT title, domain FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            if not drow:
                raise ValueError(f"Manuscript '{doc_id}' not found")
            dom = str(drow["domain"])
            title = str(drow["title"] or doc_id)
            existing = s_local.get_doc_passage_translations(dom, doc_id)
            prows = s_local.conn.execute(
                "SELECT passage_id, seq_idx, raw_text FROM passages WHERE doc_id = ? AND seq_idx >= ? ORDER BY seq_idx ASC",
                (doc_id, start_seq),
            ).fetchall()
            targets = [
                r for r in prows
                if str(r["raw_text"] or "").strip()
                and (overwrite or not (int(r["seq_idx"]) in existing and existing[int(r["seq_idx"])].get("english")))
            ]
            if max_chunks > 0:
                targets = targets[:max_chunks]
            if not targets:
                return {"doc_id": doc_id, "translated": 0, "summary": f"All passages in '{title}' are already translated!"}
            done = 0
            dis_count = 0
            for idx, r in enumerate(targets, 1):
                seq = int(r["seq_idx"])
                pid = int(r["passage_id"])
                hints = s_local.get_passage_glossary_hints(pid, dom)
                report(
                    (idx - 1) / len(targets),
                    f"[{idx}/{len(targets)}] Translating passage #{seq + 1} of {doc_id}"
                    + (f" (with {len(hints)} glossary hints)..." if hints else "..."),
                )
                res = translate_passage(
                    router=router,
                    arabic_text=str(r["raw_text"])[:3200],
                    target_term=None,
                    model=model,
                    provider="lemonade",
                    domain=dom,
                    glossary_hints=hints,
                )
                dis = res.get("disagreements") or []
                dis_count += len(dis)
                s_local.save_passage_translation(
                    dom,
                    doc_id,
                    seq,
                    res["english"],
                    model_used=res.get("model_used") or (model or ""),
                    notes={"hints_used": res.get("hints_used") or [], "disagreements": dis},
                )
                done += 1
        finally:
            s_local.close()
        return {
            "doc_id": doc_id,
            "translated": done,
            "disagreements": dis_count,
            "summary": f"Translated {done} passage(s) of {doc_id}" + (f" ({dis_count} glossary disagreement(s) flagged!)" if dis_count else " (saved to Curation Vault)"),
        }

    def _job_fetch_iiif(payload: dict[str, Any], report) -> dict[str, Any]:
        url = str(payload.get("manifest_url") or "").strip()
        if not url:
            raise ValueError("manifest_url is required")
        name = str(payload.get("name") or "iiif_batch").strip()
        out_dir = data_root / "scans" / name
        start_p = int(payload.get("start_page", 1))
        max_p = int(payload.get("max_pages", 3))
        width = int(payload.get("width", 1600))
        report(0.15, f"Fetching {max_p} folios (from p.{start_p}) via IIIF -> {out_dir}...")
        info = fetch_iiif_folios(manifest_url=url, out_dir=out_dir, start_page=start_p, max_pages=max_p, width=width)
        return {**info, "out_dir": str(out_dir), "summary": f"Downloaded {len(info['downloaded_files'])} folios for {info['title']}"}

    def _job_ocr_kraken(payload: dict[str, Any], report) -> dict[str, Any]:
        images_dir = Path(str(payload.get("images_dir") or ""))
        if not images_dir.exists():
            raise ValueError(f"images_dir not found: {images_dir}")
        doc_id = str(payload.get("doc_id") or images_dir.name)
        title = str(payload.get("title") or doc_id)
        region = str(payload.get("region") or "")
        kmodel = str(payload.get("kraken_model") or "~/kraken-models/muharaf_rec_best.mlmodel")
        out_json = data_root / "corpora" / "openiti" / "target" / f"{doc_id}.ocr.json"
        report(0.1, f"Running WSL2 Kraken HTR on {images_dir}...")
        ocr_rt = HybridOcrRouter(
            local_engine="kraken_wsl",
            lemonade_url=lemonade_url,
            kraken_model=kmodel,
            allow_gemini_escalation=False,
        )
        doc = ocr_rt.process_folder(
            images_dir=images_dir,
            doc_id=doc_id,
            title=title,
            region=region,
            domain=payload.get("domain", domain),
            output_json=out_json,
        )
        return {
            "output_json": str(out_json),
            "pages": len(doc.pages),
            "summary": f"Kraken OCR finished {len(doc.pages)} pages -> {out_json.name}",
        }

    def _job_iiif_ocr_ingest(payload: dict[str, Any], report) -> dict[str, Any]:
        """Unified 1-click workflow: optional IIIF Download -> Kraken WSL2 HTR -> Auto-Ingest -> Auto-Translate."""
        import re as _re
        from rediscover.core.network import build_networks
        from rediscover.core.pipeline import load_reference_vocab, run_pipeline
        from rediscover.domains.registry import get_domain_pack

        dom = str(payload.get("domain") or "arabic_premodern")
        manifest_url = str(payload.get("manifest_url") or "").strip()
        raw_name = str(payload.get("doc_id") or payload.get("name") or "ocr_manuscript").strip()
        safe_name = _re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("_") or "ocr_manuscript"
        title = str(payload.get("title") or safe_name)
        region = str(payload.get("region") or "")
        languages = str(payload.get("languages") or "")
        script_guess = str(payload.get("script_guess") or "")
        images_dir = Path(str(payload.get("images_dir") or (data_root / "scans" / safe_name)))
        allow_gemini = bool(payload.get("allow_gemini", False))
        auto_ingest = bool(payload.get("auto_ingest", True))
        auto_translate = bool(payload.get("auto_translate", False))
        translate_model = payload.get("translate_model") or None
        engine = str(payload.get("engine") or "kraken_wsl").strip()
        if engine not in {"kraken_wsl", "lemonade_vlm", "kraken_vlm_hybrid"}:
            engine = "kraken_wsl"
        lemonade_model = payload.get("lemonade_model") or payload.get("model") or None
        kraken_preset = payload.get("kraken_preset") or payload.get("kraken_script") or None
        explicit_kmodel = payload.get("kraken_model") or None

        if engine in {"lemonade_vlm", "kraken_vlm_hybrid"}:
            dl_models = router.list_downloaded_models()
            vis_ids = [m["id"] for m in dl_models if "vision" in (m.get("labels") or [])]
            if not vis_ids:
                raise ValueError("No vision-capable models are downloaded on Lemonade Server.")
            if lemonade_model and lemonade_model not in vis_ids:
                raise ValueError(
                    f"Selected Lemonade model '{lemonade_model}' does not have 'vision' capability. "
                    f"Pick a vision model such as: {', '.join(vis_ids[:5])}"
                )
            if not lemonade_model:
                lemonade_model = router.pick_best_model(role="vision")

        dl_count = 0
        if manifest_url and not payload.get("skip_download"):
            start_p = int(payload.get("start_page", 1))
            max_p = int(payload.get("max_pages", 3))
            width = int(payload.get("width", 2600))
            report(0.08, f"Downloading {max_p} high-res folio(s) ({width}px) from IIIF -> {images_dir.name}...")
            info = fetch_iiif_folios(
                manifest_url=manifest_url, out_dir=images_dir, start_page=start_p, max_pages=max_p, width=width
            )
            dl_count = len(info.get("downloaded_files") or [])
            if not payload.get("title") and info.get("title"):
                title = str(info["title"])

        if not images_dir.exists():
            raise ValueError(f"Scan folder not found: {images_dir}")

        kinfo = resolve_kraken_model(
            preset=kraken_preset,
            languages=languages,
            script_guess=script_guess,
            title=title,
            explicit_path=explicit_kmodel,
        )
        kmodel = kinfo["path"]
        preprocess_mode = str(payload.get("preprocess_mode") or "auto").strip()
        lang_hint = (
            "Medieval Hebrew or Judaeo-Arabic manuscript"
            if kinfo.get("script") == "hebrew"
            else "premodern Arabic manuscript"
        )

        eng_label = (
            f"Lemonade Vision VLM ({lemonade_model})"
            if engine == "lemonade_vlm"
            else (
                f"Kraken [{kinfo['label']}] + Lemonade Vision ({lemonade_model})"
                if engine == "kraken_vlm_hybrid"
                else f"WSL2 Kraken HTR [{kinfo['label']}, preprocess={preprocess_mode}]"
            )
        )
        report(0.28, f"Running {eng_label} on {images_dir.name}" + (" (+ Gemini escalation)..." if allow_gemini else "..."))
        corpus_dir = data_root / "corpora" / ("openiti" if dom == "arabic_premodern" else dom) / "target"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        out_json = corpus_dir / f"{safe_name}.ocr.json"
        ocr_rt = HybridOcrRouter(
            local_engine=engine,
            lemonade_url=lemonade_url,
            lemonade_model=lemonade_model,
            kraken_model=kmodel,
            allow_gemini_escalation=allow_gemini,
            preprocess_mode=preprocess_mode,
            script_hint=str(kinfo.get("script") or "arabic"),
        )
        ocr_doc = ocr_rt.process_folder(
            images_dir=images_dir,
            doc_id=safe_name,
            title=title,
            region=region,
            domain=dom,
            language_hint=lang_hint,
            output_json=out_json,
        )
        ingested_stats: dict[str, Any] = {}
        if auto_ingest:
            report(0.65, f"Auto-ingesting {out_json.name} into '{dom}' & rebuilding networks...")
            files = sorted(
                p for p in corpus_dir.glob("*") if p.is_file() and (p.name.endswith(".ocr.json") or p.suffix != ".json")
            )
            mpath = corpus_dir / "manifest.json"
            meta_map: dict[str, dict] = {}
            if mpath.exists():
                for entry in json.loads(mpath.read_text(encoding="utf-8")):
                    if "filename" in entry:
                        meta_map[entry["filename"]] = entry
            vocab_files = {
                "arabic_premodern": data_root / "vocabs" / "arabic_layer0_general.json",
                "greek_ancient": data_root / "vocabs" / "greek_layer0_general.json",
                "latin_medieval": data_root / "vocabs" / "layer0_latin_general.json",
                "sanskrit_ayurveda": data_root / "vocabs" / "layer0_sanskrit_general.json",
            }
            vocab_path = vocab_files.get(dom)
            if vocab_path is not None:
                if not vocab_path.exists():
                    raise FileNotFoundError(f"Layer-0 reference vocab missing: {vocab_path} (refusing to ingest without reference vocab)")
                ref_vocab, hf_vocab = load_reference_vocab([vocab_path], high_freq_min_docs=4 if dom == "arabic_premodern" else 2)
            else:
                ref_vocab, hf_vocab = (set(), set())
            pack = get_domain_pack(dom, min_rasm_len=4)
            s_local = RediscoverStore(db_p)
            try:
                run_pipeline(
                    pack=pack,
                    store=s_local,
                    corpus_files=files,
                    metadata_by_filename=meta_map,
                    reference_vocab=ref_vocab,
                    high_freq_vocab=hf_vocab,
                    min_docs=2,
                )
                build_networks(store=s_local, domain=dom)
                s_local.restore_curation()
                report(0.84, "Syncing official dictionaries against updated clusters...")
                didx = _dict_index_for(dom)
                if didx.stats().get("loaded"):
                    s_local.sync_dictionary_statuses(didx, domain=dom)
                ingested_stats = s_local.summary_stats(domain=dom)
            finally:
                s_local.close()

        translated_pages = 0
        translation_disagreements = 0
        translation_error = ""
        if auto_translate:
            s_tr = RediscoverStore(db_p)
            try:
                if auto_ingest:
                    prows = s_tr.conn.execute(
                        "SELECT passage_id, seq_idx, raw_text FROM passages WHERE doc_id = ? ORDER BY seq_idx ASC",
                        (safe_name,),
                    ).fetchall()
                    targets = [
                        (int(r["passage_id"]), int(r["seq_idx"]), str(r["raw_text"] or "").strip())
                        for r in prows
                        if str(r["raw_text"] or "").strip()
                    ]
                else:
                    targets = [
                        (None, idx, str(pg.text or "").strip())
                        for idx, pg in enumerate(ocr_doc.pages)
                        if str(pg.text or "").strip()
                    ]
                for idx, (pid, seq, raw_txt) in enumerate(targets, 1):
                    hints = s_tr.get_passage_glossary_hints(pid, dom) if pid is not None else []
                    frac = 0.88 + 0.11 * ((idx - 1) / max(1, len(targets)))
                    report(
                        frac,
                        f"Translating folio {idx}/{len(targets)} of {safe_name} on Lemonade"
                        + (f" ({len(hints)} glossary hints)..." if hints else "..."),
                    )
                    res = translate_passage(
                        router=router,
                        arabic_text=raw_txt[:3200],
                        target_term=None,
                        model=translate_model,
                        provider="lemonade",
                        domain=dom,
                        glossary_hints=hints,
                    )
                    dis = res.get("disagreements") or []
                    translation_disagreements += len(dis)
                    s_tr.save_passage_translation(
                        dom,
                        safe_name,
                        seq,
                        res["english"],
                        model_used=res.get("model_used") or (translate_model or ""),
                        notes={"hints_used": res.get("hints_used") or [], "disagreements": dis},
                    )
                    translated_pages += 1
            except Exception as exc:
                translation_error = str(exc)
            finally:
                s_tr.close()

        tr_note = ""
        if auto_translate:
            if translated_pages:
                tr_note = f" & translated {translated_pages} passage(s)" + (
                    f" ({translation_disagreements} glossary disagreement(s) flagged!)" if translation_disagreements else ""
                )
            elif translation_error:
                tr_note = f" (auto-translate failed: {translation_error})"

        return {
            "doc_id": safe_name,
            "kraken_model_id": kinfo["id"],
            "kraken_model_label": kinfo["label"],
            "downloaded_folios": dl_count,
            "ocr_pages": len(ocr_doc.pages),
            "output_json": str(out_json),
            "auto_ingested": auto_ingest,
            "auto_translated": auto_translate,
            "translated_pages": translated_pages,
            "translation_disagreements": translation_disagreements,
            "stats": ingested_stats,
            "summary": (
                f"OCR Studio complete [{kinfo['id']}]: {len(ocr_doc.pages)} page(s) transcribed for {safe_name}"
                + (" & auto-ingested into DB" if auto_ingest else f" -> {out_json.name}")
                + tr_note
            ),
        }

    def _job_research_plan(payload: dict[str, Any], report) -> dict[str, Any]:
        dom = payload.get("domain", domain)
        s_local = RediscoverStore(db_p)
        try:
            plan = payload.get("plan") or propose_research_plan(
                s_local, syriac_index=syriac_index, domain=dom, max_targets=int(payload.get("max_targets", 6))
            )
            return execute_research_plan(
                store=s_local,
                router=router,
                reports_dir=reports_dir,
                plan=plan,
                syriac_index=syriac_index,
                model=payload.get("model") or None,
                run_llm=bool(payload.get("run_llm", True)),
                on_progress=report,
            )
        finally:
            s_local.close()

    def _job_agentic_research(payload: dict[str, Any], report) -> dict[str, Any]:
        from rediscover.core.agentic_researcher import AgenticResearcher

        dom = str(payload.get("domain") or domain)
        goal = str(payload.get("goal") or "Investigate top clean dictionary-unmatched terms and corpus gaps.").strip()
        s_local = RediscoverStore(db_p)
        try:
            agent = AgenticResearcher(
                store=s_local,
                router=router,
                data_root=data_root,
                syriac_index=syriac_index,
                allow_fetch=bool(payload.get("allow_fetch", False)),
                model=payload.get("model") or None,
                min_free_gb=float(payload.get("min_free_gb", 20.0)),
                max_scan_cache_gb=float(payload.get("max_scan_cache_gb", 10.0)),
                max_fetches_per_run=int(payload.get("max_fetches", 3)),
                enable_skeptic=bool(payload.get("enable_skeptic", True)),
                auto_save_hypothesis=True,
            )
            return agent.run(
                goal=goal,
                domain=dom,
                max_steps=max(2, min(16, int(payload.get("max_steps", 8)))),
                reports_dir=reports_dir,
                on_progress=report,
                playbook=str(payload.get("playbook") or "mystery_lexicon"),
                lens=str(payload.get("lens") or "general_research"),
                custom_instructions=str(payload.get("custom_instructions") or ""),
            )
        finally:
            s_local.close()

    def _job_fair_export(payload: dict[str, Any], report) -> dict[str, Any]:
        dom = payload.get("domain", domain)
        ver = str(payload.get("version") or "0.1.0")
        sub = str(payload.get("out_subdir") or f"{dom}_v{ver}")
        out_dir = exports_dir / sub
        report(0.2, f"Generating FAIR release bundle ({dom} v{ver})...")
        s_local = RediscoverStore(db_p)
        try:
            res = export_fair_release(
                store=s_local,
                out_dir=out_dir,
                domain=dom,
                dict_index=dict_index,
                syriac_index=syriac_index,
                max_tei_entries=int(payload.get("max_tei_entries", 500)),
                version=ver,
            )
        finally:
            s_local.close()
        return res

    def _job_publish_site(payload: dict[str, Any], report) -> dict[str, Any]:
        dom = payload.get("domain", domain)
        out_dir = data_root / "site"
        report(0.25, f"Publishing static GitHub Pages showcase ({dom}) -> {out_dir}...")
        s_local = RediscoverStore(db_p)
        try:
            return publish_static_showcase(
                store=s_local,
                out_dir=out_dir,
                domain=dom,
                syriac_index=syriac_index,
                max_entries=int(payload.get("max_entries", 250)),
            )
        finally:
            s_local.close()

    def _job_extract_procedures_llm(payload: dict[str, Any], report) -> dict[str, Any]:
        """Batch LLM extraction of structured recipes, treatments & technical procedures."""
        dom = str(payload.get("domain") or domain)
        doc_id = str(payload.get("doc_id") or "").strip()
        start_seq = int(payload.get("start_seq", 0))
        max_passages = int(payload.get("max_passages", 15))
        skip_existing = bool(payload.get("skip_existing", True))
        model = payload.get("model") or None

        s_local = RediscoverStore(db_p)
        try:
            existing_keys: set[tuple[str, int]] = set()
            if skip_existing:
                for r in s_local.conn.execute(
                    "SELECT DISTINCT doc_id, seq_idx FROM extracted_procedures WHERE domain = ?",
                    (dom,),
                ).fetchall():
                    existing_keys.add((str(r["doc_id"]), int(r["seq_idx"])))

            targets: list[dict[str, Any]] = []
            if doc_id:
                drow = s_local.conn.execute(
                    "SELECT doc_id, title FROM documents WHERE doc_id = ?", (doc_id,)
                ).fetchone()
                dtitle = str(drow["title"]) if drow else doc_id
                prows = s_local.conn.execute(
                    "SELECT passage_id, seq_idx, raw_text FROM passages WHERE doc_id = ? AND seq_idx >= ? ORDER BY seq_idx ASC",
                    (doc_id, start_seq),
                ).fetchall()
                for pr in prows:
                    txt = str(pr["raw_text"] or "").strip()
                    if len(txt) < 60:
                        continue
                    if skip_existing and (doc_id, int(pr["seq_idx"])) in existing_keys:
                        continue
                    targets.append(
                        {
                            "doc_id": doc_id,
                            "doc_title": dtitle,
                            "seq_idx": int(pr["seq_idx"]),
                            "passage_id": int(pr["passage_id"]),
                            "text": txt,
                        }
                    )
                    if max_passages > 0 and len(targets) >= max_passages:
                        break
            else:
                idx = build_procedure_index(s_local, domain=dom)
                for p in idx.get("procedures") or []:
                    did = str(p["doc_id"])
                    sq = int(p["seq_idx"])
                    if skip_existing and (did, sq) in existing_keys:
                        continue
                    prow = s_local.conn.execute(
                        "SELECT raw_text FROM passages WHERE passage_id = ?", (p["passage_id"],)
                    ).fetchone()
                    txt = str(prow["raw_text"]) if prow else str(p.get("snippet") or "")
                    targets.append(
                        {
                            "doc_id": did,
                            "doc_title": str(p.get("doc_title") or did),
                            "seq_idx": sq,
                            "passage_id": int(p["passage_id"]),
                            "text": txt,
                        }
                    )
                    if max_passages > 0 and len(targets) >= max_passages:
                        break
                if not targets:
                    prows = s_local.conn.execute(
                        """
                        SELECT p.passage_id, p.doc_id, p.seq_idx, p.raw_text, d.title AS doc_title
                        FROM passages p JOIN documents d ON d.doc_id = p.doc_id
                        WHERE d.domain = ? AND LENGTH(p.raw_text) >= 180
                        ORDER BY LENGTH(p.raw_text) DESC
                        LIMIT ?
                        """,
                        (dom, max(max_passages * 3, 40)),
                    ).fetchall()
                    for pr in prows:
                        did = str(pr["doc_id"])
                        sq = int(pr["seq_idx"])
                        if skip_existing and (did, sq) in existing_keys:
                            continue
                        targets.append(
                            {
                                "doc_id": did,
                                "doc_title": str(pr["doc_title"] or did),
                                "seq_idx": sq,
                                "passage_id": int(pr["passage_id"]),
                                "text": str(pr["raw_text"] or ""),
                            }
                        )
                        if max_passages > 0 and len(targets) >= max_passages:
                            break

            extracted_total = 0
            passages_with_procs = 0
            errors = 0
            consec_errors = 0
            total = len(targets)
            for i, t in enumerate(targets, 1):
                err_txt = f" · {errors} err" if errors else ""
                report(
                    (i - 1) / max(1, total),
                    f"[{i}/{total}{err_txt}] Extracting procedures from {t['doc_title']} §{t['seq_idx']}...",
                )
                try:
                    res = extract_structured_procedures(
                        router=router,
                        text=t["text"],
                        domain=dom,
                        doc_id=t["doc_id"],
                        doc_title=t["doc_title"],
                        seq_idx=t["seq_idx"],
                        passage_id=t["passage_id"],
                        model=model,
                        store=s_local,
                        persist=True,
                        lens=str(payload.get("lens") or "general_research"),
                    )
                    if res["procedure_count"] > 0:
                        passages_with_procs += 1
                        extracted_total += int(res["procedure_count"])
                    consec_errors = 0
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors += 1
                    consec_errors += 1
                    report((i - 1) / max(1, total), f"[{i}/{total}] Skipped {t['doc_id']} §{t['seq_idx']}: {str(exc)[:110]}")
                    if consec_errors >= 5:
                        raise RuntimeError(f"Aborted after {consec_errors} consecutive errors (last: {exc})") from exc
        finally:
            s_local.close()
        scope_lbl = doc_id or f"top candidates in {dom}"
        return {
            "passages_scanned": total,
            "passages_with_procedures": passages_with_procs,
            "extracted_procedures": extracted_total,
            "errors": errors,
            "summary": f"Extracted {extracted_total} structured procedure(s) from {passages_with_procs}/{total} passages ({scope_lbl})",
        }

    job_manager = JobManager(
        db_p,
        handlers={
            "dict_sync": _job_dict_sync,
            "analyze_batch": _job_analyze_batch,
            "reanalyze_stale": _job_reanalyze_stale,
            "reanalyze_cohort": _job_reanalyze_cohort,
            "translate_manuscript": _job_translate_manuscript,
            "fetch_iiif": _job_fetch_iiif,
            "ocr_kraken": _job_ocr_kraken,
            "iiif_ocr_ingest": _job_iiif_ocr_ingest,
            "research_plan": _job_research_plan,
            "agentic_research": _job_agentic_research,
            "fair_export": _job_fair_export,
            "publish_site": _job_publish_site,
            "extract_procedures_llm": _job_extract_procedures_llm,
            "lexicon_audit": _job_lexicon_audit,
            "reanalyze_dossier_errors": _job_reanalyze_dossier_errors,
            "online_dict_batch": _job_online_dict_batch,
        },
    )

    from rediscover.social.router import register_social_routes

    social_store_box: list[Any] = []

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        job_manager.start()
        try:
            yield
        finally:
            job_manager.stop()
            for ss in social_store_box:
                ss.close()
            store.close()

    app = FastAPI(title="Rediscover Explorer", version="0.5.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    s_store, _ = register_social_routes(
        app,
        social_db_path=data_root / "social.db",
        router_llm=router,
        job_manager=job_manager,
        data_root=data_root,
    )
    social_store_box.append(s_store)

    @app.middleware("http")
    async def _no_stale_static_cache(request, call_next):
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-cache, must-revalidate"
        return resp

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/domains")
    def api_domains() -> dict[str, Any]:
        loaded = store.list_loaded_domains()
        return {"default_domain": domain, "domains": loaded}

    @app.get("/api/stats")
    def api_stats(active_domain: str = Query(domain, alias="domain")) -> dict[str, Any]:
        return store.summary_stats(domain=active_domain)

    @app.get("/api/llm/models")
    def api_llm_models() -> dict[str, Any]:
        try:
            models = router.list_downloaded_models()
            chat_models = [m["id"] for m in models if "chat" in (m.get("labels") or [])]
            vision_models = [m["id"] for m in models if "vision" in (m.get("labels") or [])]
            capabilities = {m["id"]: list(m.get("labels") or []) for m in models}
            default_model = router.pick_best_model(role="dossier")
            default_vision = router.pick_best_model(role="vision") if vision_models else None
            return {
                "online": True,
                "lemonade_url": router.lemonade_url,
                "default_model": default_model,
                "default_vision_model": default_vision,
                "models": chat_models,
                "vision_models": vision_models,
                "capabilities": capabilities,
            }
        except Exception as exc:
            return {
                "online": False,
                "lemonade_url": router.lemonade_url,
                "default_model": None,
                "default_vision_model": None,
                "models": [],
                "vision_models": [],
                "capabilities": {},
                "error": str(exc),
            }

    @app.get("/api/graph/texts")
    def api_graph_texts(
        active_domain: str = Query(domain, alias="domain"),
        mode: str = Query("top_k"),
        top_k: int = Query(3, ge=1, le=15),
        min_containment: float = Query(0.25, ge=0.05, le=1.0),
        min_shared: int = Query(5, ge=1),
        source_types: str | None = Query(None),
        disciplines: str | None = Query(None),
        genizah_bridges_only: bool = Query(False),
        hide_isolated: bool = Query(True),
    ) -> dict[str, Any]:
        sources = [s.strip() for s in source_types.split(",") if s.strip()] if source_types else None
        disc_list = [d.strip() for d in disciplines.split(",") if d.strip()] if disciplines else None
        data = store.get_text_network(
            domain=active_domain,
            min_shared=min_shared,
            mode=mode,
            top_k=top_k,
            min_containment=min_containment,
            source_types=sources,
            disciplines=disc_list,
            genizah_bridges_only=genizah_bridges_only,
            hide_isolated=hide_isolated,
        )
        for e in data["edges"]:
            e["top_terms_romanized"] = [
                store._romanize_for_domain(active_domain, t) for t in e.get("top_terms", [])
            ]
        return data

    @app.get("/api/graph/guilds")
    def api_graph_guilds(
        active_domain: str = Query(domain, alias="domain"),
        limit_nodes: int = Query(90, ge=10, le=250),
        min_docs: int = Query(2, ge=2),
        max_docs: int | None = Query(None, ge=2),
        min_co_docs: int = Query(2, ge=2),
        discipline: str | None = Query(None),
    ) -> dict[str, Any]:
        return store.get_guild_network(
            domain=active_domain,
            limit_nodes=limit_nodes,
            min_docs=min_docs,
            max_docs=max_docs,
            min_co_docs=min_co_docs,
            discipline=discipline or None,
        )

    @app.get("/api/clusters")
    def api_clusters(
        active_domain: str = Query(domain, alias="domain"),
        limit: int = Query(100, ge=1, le=500),
        min_docs: int = Query(2, ge=2),
        max_docs: int | None = Query(None, ge=2),
        min_variants: int = Query(1, ge=1),
        attestation_kind: str | None = Query(None),
        exclude_near_known: bool = Query(True),
        q: str | None = Query(None),
        category: str | None = Query(None),
        mysteries_only: bool = Query(False),
        homographs_only: bool = Query(False),
        analyzed_only: bool = Query(False),
        source_type: str | None = Query(None),
        discipline: str | None = Query(None),
        dict_status: str | None = Query(None),
        audit_verdict: str | None = Query(None),
        hide_seen: bool = Query(False),
        stale_only: bool = Query(False),
    ) -> list[dict[str, Any]]:
        from rediscover.core.exporter import classify_ai_model_tier
        from rediscover.core.lexicon_audit import (
            get_audit_map_for_clusters,
            list_cluster_ids_by_audit_verdict,
            list_cluster_ids_by_external_signal,
        )

        # Support sidebar dict_status="audit:<verdict>", "ext:<signal>", or "tier:<model_tier>" shorthand
        eff_audit_verdict = (audit_verdict or "").strip()
        eff_ext_signal = ""
        eff_model_tier = ""
        eff_dict_status = dict_status or None
        if eff_dict_status and eff_dict_status.startswith("audit:"):
            eff_audit_verdict = eff_dict_status.split(":", 1)[1].strip()
            eff_dict_status = None
        elif eff_dict_status and eff_dict_status.startswith("ext:"):
            eff_ext_signal = eff_dict_status.split(":", 1)[1].strip()
            eff_dict_status = None
        elif eff_dict_status and eff_dict_status.startswith("tier:"):
            eff_model_tier = eff_dict_status.split(":", 1)[1].strip()
            eff_dict_status = None

        stale_map: dict[int, dict[str, Any]] = {}
        try:
            st = compute_batch_staleness(store, domain=active_domain, limit=500)
            for it in st.get("items") or []:
                stale_map[int(it["cluster_id"])] = it
        except Exception:
            pass

        if eff_audit_verdict or eff_ext_signal:
            if eff_ext_signal:
                audit_cids = list_cluster_ids_by_external_signal(
                    audit_db_path, signal=eff_ext_signal, domain=active_domain, limit=max(limit * 2, 200)
                )
            else:
                audit_cids = list_cluster_ids_by_audit_verdict(
                    audit_db_path, verdict=eff_audit_verdict, domain=active_domain, limit=max(limit * 2, 200)
                )
            if not audit_cids:
                return []
            audit_cid_set = set(audit_cids)
            rows = store.top_clusters(
                domain=active_domain,
                limit=500,
                exclude_near_known=False,
                attestation_kind=attestation_kind or None,
                min_variants=1,
                min_docs=1,
                max_docs=None,
                search=q or None,
                category=category or None,
                mysteries_only=mysteries_only,
                homographs_only=homographs_only,
                analyzed_only=analyzed_only or stale_only,
                source_type=source_type or None,
                discipline=discipline or None,
                dict_status=None,
                hide_seen=hide_seen,
            )
            # Also guarantee audited clusters outside top-500 are included directly
            seen_ids = {int(r["cluster_id"]) for r in rows}
            filtered_rows = [r for r in rows if int(r["cluster_id"]) in audit_cid_set]
            for cid in audit_cids:
                if cid in seen_ids or len(filtered_rows) >= limit:
                    continue
                det = store.cluster_detail(cid)
                if not det or det.get("domain") != active_domain:
                    continue
                doss = det.get("dossier") or {}
                filtered_rows.append(
                    {
                        "cluster_id": cid,
                        "domain": det["domain"],
                        "variant_key": det["variant_key"],
                        "canonical_form": det["canonical_form"],
                        "romanized": det.get("romanized") or det["canonical_form"],
                        "variant_forms": det.get("variant_forms") or {},
                        "doc_count": det["doc_count"],
                        "total_occurrences": det["total_occurrences"],
                        "idf_score": det.get("idf_score", 0.0),
                        "attestation_kind": det.get("attestation_kind", "independent"),
                        "dict_status": det.get("dict_status", "unchecked"),
                        "dict_meta": det.get("dict_meta") or {},
                        "english_gloss": doss.get("english_gloss", ""),
                        "category": doss.get("category", ""),
                        "is_mystery": bool(doss.get("is_mystery")),
                        "homograph_flag": bool(doss.get("homograph_flag")),
                        "user_note": "",
                        "last_seen_at": "",
                    }
                )
            rows = filtered_rows
        else:
            rows = store.top_clusters(
                domain=active_domain,
                limit=limit if not (stale_only or eff_model_tier) else min(1500, max(limit * 6, 400)),
                exclude_near_known=exclude_near_known if not eff_model_tier else False,
                attestation_kind=attestation_kind or None,
                min_variants=min_variants,
                min_docs=min_docs,
                max_docs=max_docs,
                search=q or None,
                category=category or None,
                mysteries_only=mysteries_only,
                homographs_only=homographs_only,
                analyzed_only=analyzed_only or stale_only or bool(eff_model_tier),
                source_type=source_type or None,
                discipline=discipline or None,
                dict_status=eff_dict_status,
                hide_seen=hide_seen,
            )

        out = []
        for r in rows:
            s_info = stale_map.get(int(r["cluster_id"]))
            r["is_stale"] = bool(s_info)
            r["stale_reasons"] = s_info["reasons"] if s_info else []
            r_tier = classify_ai_model_tier(r.get("model_used"))
            r["ai_model_tier"] = r_tier
            if stale_only and not s_info:
                continue
            if eff_model_tier and r_tier != eff_model_tier:
                continue
            out.append(r)
            if len(out) >= limit:
                break
        audit_map = get_audit_map_for_clusters(audit_db_path, [int(r["cluster_id"]) for r in out])
        for r in out:
            ainfo = audit_map.get(int(r["cluster_id"]))
            if ainfo:
                r["audit_verdict"] = ainfo["semantic_verdict"]
                r["audit_reason"] = ainfo["audit_reason"]
                r["external_dict_signal"] = ainfo.get("external_dict_signal", "unchecked")
                r["external_hit_count"] = ainfo.get("external_hit_count", 0)
                r["external_top_source"] = ainfo.get("external_top_source", "")
                r["external_top_url"] = ainfo.get("external_top_url", "")
                r["external_found_source"] = ainfo.get("external_found_source", "")
                r["external_found_url"] = ainfo.get("external_found_url", "")
                r["llm_model_checked"] = ainfo.get("llm_model_checked", "")
                r["llm_knows_word"] = ainfo.get("llm_knows_word")
        return out

    def _enrich_cluster_detail(detail: dict[str, Any]) -> dict[str, Any]:
        from rediscover.core.exporter import classify_ai_model_tier
        from rediscover.core.lexicon_audit import build_external_portal_links, get_cluster_audit

        cid = int(detail["cluster_id"])
        if detail.get("dossier"):
            detail["dossier"]["ai_model_tier"] = classify_ai_model_tier(detail["dossier"].get("model_used"))
        if detail.get("domain") == "arabic_premodern":
            forms = [detail["canonical_form"]] + list((detail.get("variant_forms") or {}).keys())[:4]
            detail["syriac_cognates"] = syriac_index.lookup_arabic_cognates(forms, max_results=6)
            detail["classical_etymons"] = lookup_classical_etymons(
                forms, romanized=detail.get("romanized", ""), max_results=4
            )
        else:
            detail["syriac_cognates"] = []
            detail["classical_etymons"] = []
        try:
            detail["explicit_synonyms"] = list_explicit_synonyms(store, cluster_id=cid, limit=20)
        except Exception:
            detail["explicit_synonyms"] = []
        note_row = store.get_cluster_note(detail["domain"], detail["variant_key"])
        detail["user_note"] = note_row["note"] if note_row else ""
        detail["user_note_updated_at"] = note_row["updated_at"] if note_row else ""
        detail["revisions"] = store.list_dossier_revisions(domain=detail["domain"], variant_key=detail["variant_key"], limit=20)
        detail["staleness"] = compute_cluster_staleness(store, cid)
        detail["lexicon_audit"] = get_cluster_audit(audit_db_path, cid)
        detail["external_portal_links"] = build_external_portal_links(
            detail["domain"], detail["canonical_form"], romanized=detail.get("romanized", "")
        )
        return detail

    @app.get("/api/clusters/{cluster_id}")
    def api_cluster_detail(cluster_id: int) -> dict[str, Any]:
        detail = store.cluster_detail(cluster_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Cluster not found")
        return _enrich_cluster_detail(detail)

    @app.get("/api/clusters/{cluster_id}/witnesses")
    def api_cluster_witnesses(
        cluster_id: int,
        max_witnesses: int = Query(5, ge=2, le=10),
        window_tokens: int = Query(12, ge=4, le=30),
    ) -> dict[str, Any]:
        try:
            return compare_witnesses(store, cluster_id, max_witnesses=max_witnesses, window_tokens=window_tokens)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/synonyms/explicit")
    def api_explicit_synonyms(
        active_domain: str | None = Query(None, alias="domain"),
        cluster_id: int | None = Query(None),
        language: str | None = Query(None),
        limit: int = Query(100, ge=1, le=500),
    ) -> dict[str, Any]:
        return {
            "summary": explicit_synonym_summary(store),
            "items": list_explicit_synonyms(store, domain=active_domain, cluster_id=cluster_id, language=language, limit=limit),
        }

    @app.get("/api/eval/cross-lingual")
    def api_eval_cross_lingual(refresh: bool = Query(False)) -> dict[str, Any]:
        latest = data_root / "eval" / "xling_eval_latest.json"
        if latest.exists() and not refresh:
            return json.loads(latest.read_text(encoding="utf-8"))
        res = get_cross_lingual_bridges_cached(store, syriac_index=syriac_index)
        report = evaluate_cross_lingual(store, res)
        write_eval_report(report, data_root / "eval")
        return report

    @app.get("/api/curation/stats")
    def api_curation_stats() -> dict[str, Any]:
        return {"vault": store.vault.stats() if store.vault else {}, "vault_path": str(store.vault.path) if store.vault else ""}

    @app.get("/api/syriac/stats")
    def api_syriac_stats() -> dict[str, Any]:
        return syriac_index.stats()

    @app.get("/api/syriac/lookup")
    def api_syriac_lookup(q: str = Query(..., min_length=2)) -> dict[str, Any]:
        return {
            "query": q,
            "matches": syriac_index.lookup_arabic_cognates([q], max_results=10),
        }

    @app.get("/api/clusters/{cluster_id}/recipe-diff")
    def api_recipe_diff(cluster_id: int, max_versions: int = Query(8, ge=2, le=15)) -> dict[str, Any]:
        try:
            return extract_recipe_diff(store, cluster_id=cluster_id, max_versions=max_versions)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/clusters/{cluster_id}/recipe-diff/compare")
    def api_recipe_diff_llm(cluster_id: int, req: AnalyzeRequest) -> dict[str, Any]:
        try:
            return compare_recipes_with_llm(
                store=store,
                router=router,
                cluster_id=cluster_id,
                model=req.model or None,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Recipe comparison failed: {exc}")

    @app.get("/api/clusters/{cluster_id}/synonyms")
    def api_cluster_synonyms(cluster_id: int, limit: int = Query(12, ge=1, le=30)) -> list[dict[str, Any]]:
        return discover_synonyms_and_substitutes(store, cluster_id=cluster_id, limit=limit)

    @app.get("/api/bridges")
    def api_bridges(
        active_domain: str = Query(domain, alias="domain"),
        limit: int = Query(60, ge=5, le=200),
    ) -> dict[str, Any]:
        return get_cross_dataset_bridges(store, domain=active_domain, limit=limit)

    @app.get("/api/lenses")
    def api_lenses() -> dict[str, Any]:
        from rediscover.core.lenses import list_research_lenses, list_term_categories

        return {
            "lenses": list_research_lenses(data_root=data_root),
            "term_categories": list_term_categories(),
        }

    @app.get("/api/explorer/schema")
    def api_explorer_schema(
        active_domain: str = Query(domain, alias="domain"),
        lens: str = Query("general_research"),
    ) -> dict[str, Any]:
        from rediscover.core.lenses import build_explorer_schema

        return build_explorer_schema(
            store=store,
            domain=active_domain,
            lens_id=lens,
            data_root=data_root,
        )

    @app.get("/api/disciplines")
    def api_disciplines(active_domain: str = Query(domain, alias="domain")) -> dict[str, Any]:
        return {
            "domain": active_domain,
            "taxonomy": list_disciplines(),
            "disciplines": get_discipline_summary(store, domain=active_domain),
        }

    @app.get("/api/disciplines/bridges")
    def api_discipline_bridges(
        active_domain: str = Query(domain, alias="domain"),
        discipline_a: str | None = Query(None),
        discipline_b: str | None = Query(None),
        limit: int = Query(80, ge=5, le=250),
    ) -> dict[str, Any]:
        return get_cross_discipline_bridges(
            store,
            domain=active_domain,
            discipline_a=discipline_a or None,
            discipline_b=discipline_b or None,
            limit=limit,
        )

    @app.post("/api/clusters/{cluster_id}/cross-discipline-analysis")
    def api_cross_discipline_analysis(cluster_id: int, req: AnalyzeRequest) -> dict[str, Any]:
        try:
            return analyze_cross_discipline_transfer(
                store=store,
                router=router,
                cluster_id=cluster_id,
                model=req.model or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Cross-discipline analysis failed: {exc}")

    @app.get("/api/cross-lingual/bridges")
    def api_cross_lingual_bridges(
        limit_cognates: int = Query(80, ge=5, le=150),
        limit_guild: int = Query(30, ge=5, le=80),
        refresh: bool = Query(False),
    ) -> dict[str, Any]:
        return get_cross_lingual_bridges_cached(
            store=store,
            syriac_index=syriac_index,
            limit_cognates=limit_cognates,
            limit_guild_candidates=limit_guild,
            force=refresh,
        )

    @app.get("/api/cross-lingual/cluster/{cluster_id}")
    def api_cross_lingual_cluster(cluster_id: int) -> dict[str, Any]:
        return find_cross_lingual_for_cluster(
            store=store,
            cluster_id=cluster_id,
            syriac_index=syriac_index,
        )

    @app.get("/api/spatiotemporal")
    def api_spatiotemporal(
        active_domain: str = Query(domain, alias="domain"),
        cluster_id: int | None = Query(None),
    ) -> dict[str, Any]:
        try:
            return compute_spatiotemporal_map(store, domain=active_domain, cluster_id=cluster_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/quality/audit")
    def api_quality_audit(
        active_domain: str = Query(domain, alias="domain"),
    ) -> dict[str, Any]:
        return audit_corpus_ocr_quality(store, domain=active_domain)

    @app.get("/api/flags")
    def api_list_flags(
        active_domain: str = Query(domain, alias="domain"),
        target_type: str | None = Query(None),
    ) -> list[dict[str, Any]]:
        return store.list_ocr_flags(domain=active_domain, target_type=target_type)

    @app.post("/api/flags")
    def api_set_flag(req: FlagRequest) -> dict[str, Any]:
        if req.target_type not in {"passage", "cluster", "document"}:
            raise HTTPException(status_code=400, detail="Invalid target_type")
        return store.upsert_ocr_flag(
            domain=req.domain,
            target_type=req.target_type,
            target_key=req.target_key,
            status=req.status,
            note=req.note,
            snippet=req.snippet,
        )

    @app.delete("/api/flags")
    def api_delete_flag(
        active_domain: str = Query(domain, alias="domain"),
        target_type: str = Query(...),
        target_key: str = Query(...),
    ) -> dict[str, Any]:
        removed = store.delete_ocr_flag(domain=active_domain, target_type=target_type, target_key=target_key)
        return {"removed": removed}

    @app.get("/api/crop/{occ_id}")
    def api_crop_occurrence(occ_id: int) -> Response:
        info = store.get_occurrence_bbox(occ_id)
        if not info or not info.get("image_path") or not info.get("bbox"):
            raise HTTPException(status_code=404, detail="No OCR image crop available for occurrence")
        png = crop_image_bbox(info["image_path"], info["bbox"])
        if png is None:
            raise HTTPException(status_code=404, detail="Could not crop image (install Pillow or verify image path)")
        return Response(content=png, media_type="image/png")

    @app.get("/api/folio/{occ_id}")
    def api_folio_occurrence(occ_id: int) -> Response:
        info = store.get_occurrence_bbox(occ_id)
        if not info or not info.get("image_path"):
            raise HTTPException(status_code=404, detail="No manuscript folio image available")
        jpg = render_folio_with_highlight(info["image_path"], info.get("bbox"))
        if jpg is None:
            raise HTTPException(status_code=404, detail="Could not render manuscript folio")
        return Response(content=jpg, media_type="image/jpeg")

    @app.post("/api/clusters/{cluster_id}/verify")
    def api_verify_dossier(cluster_id: int, req: VerifyDossierRequest) -> dict[str, Any]:
        store.verify_dossier(
            cluster_id=cluster_id,
            english_gloss=req.english_gloss,
            category=req.category,
            is_mystery=req.is_mystery,
            curator_note=req.curator_note,
            human_verified=req.human_verified,
        )
        return api_cluster_detail(cluster_id)

    @app.get("/api/collections")
    def api_list_collections(active_domain: str = Query(domain, alias="domain")) -> list[dict[str, Any]]:
        return store.list_collections(domain=active_domain)

    @app.get("/api/collections/custom")
    def api_list_custom_collections() -> dict[str, Any]:
        from rediscover.domains.custom_collection import list_custom_collections

        cols = list_custom_collections(data_root=data_root)
        # Attach live document counts from rediscover.db
        counts = {
            str(r["domain"]): int(r["n_docs"])
            for r in store.conn.execute("SELECT domain, COUNT(*) AS n_docs FROM documents GROUP BY domain").fetchall()
        }
        for c in cols:
            c["documents_ingested"] = counts.get(c["domain"], 0)
        return {"collections": cols}

    @app.get("/api/collections/starter-packs")
    def api_list_starter_packs() -> dict[str, Any]:
        from rediscover.domains.custom_collection import STARTER_PACK_CATALOG

        counts = {
            str(r["domain"]): int(r["n_docs"])
            for r in store.conn.execute("SELECT domain, COUNT(*) AS n_docs FROM documents GROUP BY domain").fetchall()
        }
        packs = []
        for pid, meta in STARTER_PACK_CATALOG.items():
            packs.append({**meta, "documents_ingested": counts.get(pid, 0)})
        return {"starter_packs": packs}

    @app.post("/api/collections/starter-packs/import")
    def api_import_starter_packs(pack_id: str | None = Query(None)) -> dict[str, Any]:
        from rediscover.domains.custom_collection import import_starter_packs

        try:
            res = import_starter_packs(
                store=store,
                pack_ids=[pack_id] if pack_id else None,
                data_root=data_root,
            )
            return {"imported": res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Starter pack import failed: {exc}") from exc

    @app.post("/api/collections/import-folder")
    def api_import_custom_folder(req: CustomFolderImportRequest) -> dict[str, Any]:
        from rediscover.domains.custom_collection import ingest_custom_collection

        src_p = Path(req.source_path.strip())
        if not src_p.exists():
            raise HTTPException(status_code=400, detail=f"Path does not exist: {src_p}")
        try:
            return ingest_custom_collection(
                source_path=src_p,
                store=store,
                domain=req.domain.strip() or None,
                title=req.title.strip() or None,
                language_profile=req.language_profile,
                default_lens=req.default_lens,
                default_discipline=req.default_discipline,
                min_docs=req.min_docs,
                reset_domain=req.reset_domain,
                build_networks=True,
                data_root=data_root,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Custom folder import failed: {exc}") from exc

    @app.post("/api/collections/import-texts")
    def api_import_custom_texts(req: CustomTextsImportRequest) -> dict[str, Any]:
        from rediscover.domains.custom_collection import ingest_inline_texts

        if not req.items:
            raise HTTPException(status_code=400, detail="Provide at least one source text item.")
        try:
            return ingest_inline_texts(
                items=req.items,
                store=store,
                domain=req.domain,
                title=req.title,
                language_profile=req.language_profile,
                default_lens=req.default_lens,
                default_discipline=req.default_discipline,
                min_docs=req.min_docs,
                reset_domain=req.reset_domain,
                data_root=data_root,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Custom text import failed: {exc}") from exc

    @app.post("/api/collections")
    def api_add_bookmark(req: BookmarkRequest) -> dict[str, Any]:
        return store.add_bookmark(
            domain=req.domain,
            collection_name=req.collection_name,
            variant_key=req.variant_key,
            canonical_form=req.canonical_form,
            romanized=req.romanized,
            note=req.note,
        )

    @app.delete("/api/collections")
    def api_remove_bookmark(
        active_domain: str = Query(domain, alias="domain"),
        collection_name: str = Query(...),
        variant_key: str = Query(...),
    ) -> dict[str, Any]:
        return {"removed": store.remove_bookmark(active_domain, collection_name, variant_key)}

    @app.get("/api/triage/queue")
    def api_triage_queue(
        active_domain: str = Query(domain, alias="domain"),
        limit: int = Query(20, ge=1, le=50),
    ) -> dict[str, Any]:
        return {
            "metrics": store.get_triage_metrics(domain=active_domain),
            "queue": store.get_triage_queue(domain=active_domain, limit=limit),
        }

    @app.post("/api/triage/review")
    def api_triage_review(req: TriageReviewRequest) -> dict[str, Any]:
        if req.verdict not in {"real_discovery", "known_term", "ocr_noise", "homograph"}:
            raise HTTPException(status_code=400, detail="Invalid verdict")
        return store.record_triage_review(
            domain=req.domain,
            variant_key=req.variant_key,
            verdict=req.verdict,
            canonical_form=req.canonical_form,
            romanized=req.romanized,
            note=req.note,
        )

    @app.post("/api/recipe-card")
    def api_recipe_card(req: RecipeCardRequest) -> dict[str, Any]:
        try:
            card = extract_recipe_card(
                router=router,
                arabic_text=req.arabic_text,
                target_term=req.target_term,
                model=req.model or None,
                domain=req.domain,
            )
            return card
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Recipe card extraction failed: {exc}")

    @app.get("/api/pharmacology/matrix")
    def api_pharmacology_matrix(
        active_domain: str = Query(domain, alias="domain"),
        source_type: str | None = Query(None),
        discipline: str | None = Query(None),
    ) -> dict[str, Any]:
        return compute_pharmacology_matrix(
            store,
            domain=active_domain,
            source_type=source_type or None,
            discipline=discipline or None,
        )

    @app.get("/api/search/semantic")
    def api_semantic_search(
        active_domain: str = Query(domain, alias="domain"),
        q: str = Query(..., min_length=2),
        limit: int = Query(20, ge=1, le=50),
        use_reranker: bool = Query(True),
    ) -> dict[str, Any]:
        return semantic_search_corpus(
            store=store,
            query=q,
            domain=active_domain,
            router=router,
            limit=limit,
            use_reranker=use_reranker,
        )

    @app.post("/api/site/publish")
    def api_publish_site(active_domain: str = Query(domain, alias="domain")) -> dict[str, Any]:
        return job_manager.enqueue(
            job_type="publish_site",
            title=f"Publish Static GitHub Pages Showcase ({active_domain})",
            payload={"domain": active_domain, "max_entries": 250},
            domain=active_domain,
        )

    @app.post("/api/clusters/{cluster_id}/analyze")
    def api_analyze_cluster(cluster_id: int, req: AnalyzeRequest) -> dict[str, Any]:
        try:
            res = analyze_cluster(
                store=store,
                router=router,
                cluster_id=cluster_id,
                model=req.model or None,
                provider=req.provider,
                role="dossier",
                include_embeddings=req.include_embeddings,
                judge_evolution=True,
            )
            detail = store.cluster_detail(cluster_id)
            if not detail:
                raise HTTPException(status_code=404, detail="Cluster not found")
            enriched = _enrich_cluster_detail(detail)
            enriched["last_evolution"] = res.get("evolution")
            return enriched
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LLM analysis failed: {exc}")

    # ------------------------------------------------- research memory, timeline & workbench
    def _attach_external_audit_fields(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from rediscover.core.lexicon_audit import get_audit_map_for_clusters

        cids = [int(it["cluster_id"]) for it in items if it.get("cluster_id")]
        audit_map = get_audit_map_for_clusters(audit_db_path, cids) if cids else {}
        for it in items:
            cid = it.get("cluster_id")
            ainfo = audit_map.get(int(cid)) if cid else None
            if ainfo:
                it["external_dict_signal"] = ainfo.get("external_dict_signal", "unchecked")
                it["external_hit_count"] = ainfo.get("external_hit_count", 0)
                it["external_top_source"] = ainfo.get("external_top_source", "")
                it["external_top_url"] = ainfo.get("external_top_url", "")
                it["external_found_source"] = ainfo.get("external_found_source", "")
                it["external_found_url"] = ainfo.get("external_found_url", "")
            else:
                it.setdefault("external_dict_signal", "unchecked")
                it.setdefault("external_hit_count", 0)
                it.setdefault("external_top_source", "")
                it.setdefault("external_top_url", "")
                it.setdefault("external_found_source", "")
                it.setdefault("external_found_url", "")
        return items

    @app.get("/api/activity")
    def api_activity(
        active_domain: str | None = Query(None, alias="domain"),
        event_type: str | None = Query(None),
        limit: int = Query(120, ge=1, le=400),
    ) -> dict[str, Any]:
        items = store.list_activity(domain=active_domain or None, event_type=event_type or None, limit=limit)
        _attach_external_audit_fields(items)
        return {"count": len(items), "items": items}

    @app.post("/api/activity/event")
    def api_log_activity(req: ActivityEventRequest) -> dict[str, Any]:
        dedupe = 10 if req.event_type == "viewed" else 2
        store.log_activity(
            domain=req.domain,
            variant_key=req.variant_key,
            event_type=req.event_type,
            canonical_form=req.canonical_form,
            romanized=req.romanized,
            detail=req.detail,
            dedupe_minutes=dedupe,
        )
        return {"ok": True}

    @app.get("/api/staleness")
    def api_staleness(
        active_domain: str | None = Query(None, alias="domain"),
        limit: int = Query(100, ge=1, le=400),
    ) -> dict[str, Any]:
        res = compute_batch_staleness(store, domain=active_domain or None, limit=limit)
        _attach_external_audit_fields(res.get("items") or [])
        return res

    @app.get("/api/revisions")
    def api_revisions(
        active_domain: str | None = Query(None, alias="domain"),
        variant_key: str | None = Query(None),
        limit: int = Query(60, ge=1, le=200),
    ) -> dict[str, Any]:
        items = store.list_dossier_revisions(domain=active_domain or None, variant_key=variant_key or None, limit=limit)
        _attach_external_audit_fields(items)
        return {"count": len(items), "items": items}

    @app.post("/api/clusters/{cluster_id}/note")
    def api_save_note(cluster_id: int, req: NoteRequest) -> dict[str, Any]:
        row = store.conn.execute(
            "SELECT domain, variant_key, canonical_form FROM clusters WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Cluster not found")
        rom = store._romanize_for_domain(row["domain"], row["canonical_form"])
        return store.save_cluster_note(
            domain=row["domain"],
            variant_key=row["variant_key"],
            note=req.note,
            canonical_form=row["canonical_form"],
            romanized=rom,
        )

    @app.get("/api/digest")
    def api_digest() -> dict[str, Any]:
        return compute_session_digest(store)

    @app.post("/api/digest/ack")
    def api_digest_ack() -> dict[str, Any]:
        dig = compute_session_digest(store)
        store.save_session_snapshot(dig["current"])
        return {"ok": True, "saved": dig["current"]}

    @app.get("/api/daily-five")
    def api_daily_five(active_domain: str = Query(domain, alias="domain")) -> dict[str, Any]:
        return {"domain": active_domain, "cards": build_daily_five(store, domain=active_domain)}

    @app.get("/api/compare-clusters")
    def api_compare_clusters(a: int = Query(...), b: int = Query(...)) -> dict[str, Any]:
        try:
            return compare_two_clusters(store, a, b)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/clusters/{cluster_id}/markdown")
    def api_cluster_markdown(cluster_id: int) -> dict[str, Any]:
        try:
            md = render_markdown_card(store, cluster_id)
            return {"cluster_id": cluster_id, "markdown": md}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ------------------------------------------------- Fragment Viewer & OCR Studio APIs
    @app.get("/api/iiif/folios")
    def api_iiif_folios(
        url: str | None = Query(None),
        doc_id: str | None = Query(None),
        width: int = Query(1200, ge=400, le=2400),
    ) -> dict[str, Any]:
        manifest_url = (url or "").strip()
        doc_title = ""
        if not manifest_url and doc_id:
            row = store.conn.execute(
                "SELECT title, metadata_json FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
            meta = json.loads(row["metadata_json"] or "{}")
            manifest_url = str(meta.get("IIIF") or meta.get("iiif_url") or "").strip()
            doc_title = str(row["title"] or doc_id)
        if not manifest_url:
            raise HTTPException(status_code=404, detail="No IIIF manifest URL available for this document")
        try:
            res = resolve_iiif_manifest(manifest_url, width=width, cache_dir=data_root / "scans" / "_iiif_cache")
            if doc_title and not res.get("title"):
                res["title"] = doc_title
            res["doc_id"] = doc_id or ""
            return res
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not load IIIF manifest: {exc}")

    @app.get("/api/scans/local")
    def api_local_scans() -> dict[str, Any]:
        scans_root = data_root / "scans"
        if not scans_root.exists():
            return {"folders": []}
        ocr_target = data_root / "corpora" / "openiti" / "target"
        ingested_docs = {
            str(r[0]).lower(): str(r[0])
            for r in store.conn.execute("SELECT doc_id FROM documents WHERE source_type = 'ocr'").fetchall()
        }
        img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
        folders: list[dict[str, Any]] = []
        for sub in sorted(scans_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("_"):
                continue
            imgs = sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in img_exts)
            if not imgs:
                continue
            info_path = sub / "iiif_manifest_info.json"
            manifest_title = sub.name
            manifest_url = ""
            if info_path.exists():
                try:
                    info = json.loads(info_path.read_text(encoding="utf-8"))
                    manifest_title = str(info.get("title") or sub.name)
                    manifest_url = str(info.get("manifest_url") or info.get("manifest_id") or "")
                except Exception:
                    pass
            has_ocr_json = any(
                p.name.lower() == f"{sub.name.lower()}.ocr.json"
                for p in (ocr_target.glob("*.ocr.json") if ocr_target.exists() else [])
            )
            folders.append(
                {
                    "folder": sub.name,
                    "title": manifest_title,
                    "manifest_url": manifest_url,
                    "images_dir": str(sub),
                    "folio_count": len(imgs),
                    "has_ocr_json": has_ocr_json,
                    "ingested_doc_id": ingested_docs.get(sub.name.lower(), ""),
                    "folios": [
                        {
                            "filename": p.name,
                            "rel_path": f"{sub.name}/{p.name}",
                            "image_url": f"/api/scans/image?path={sub.name}/{p.name}",
                        }
                        for p in imgs
                    ],
                }
            )
        return {"folders": folders}

    @app.get("/api/scans/image")
    def api_local_scan_image(path: str = Query(...)) -> FileResponse:
        scans_root = (data_root / "scans").resolve()
        target = (scans_root / path).resolve()
        try:
            target.relative_to(scans_root)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid scan path")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Scan image not found")
        return FileResponse(target)

    @app.get("/api/wellcome/search")
    def api_wellcome_search(
        q: str = Query(..., min_length=2),
        language: str = Query("ara"),
        limit: int = Query(8, ge=1, le=20),
    ) -> dict[str, Any]:
        try:
            hits = search_wellcome_manuscripts(query=q.strip(), language=language.strip(), limit=limit)
            return {"query": q, "language": language, "count": len(hits), "results": hits}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Wellcome Catalogue search failed: {exc}")

    @app.get("/api/ocr/kraken-models")
    def api_ocr_kraken_models() -> dict[str, Any]:
        """List installed WSL2 Kraken HTR model presets (Arabic Muharaf/TariMa + Medieval Hebrew BiblIA/Sephardi)."""
        return {"models": list_kraken_models()}

    @app.post("/api/ocr/vision-preview")
    def api_ocr_vision_preview(req: VisionOcrPreviewRequest) -> dict[str, Any]:
        """'Hail Mary' live single-folio diplomatic OCR using a vision-capable Lemonade multimodal model."""
        import tempfile
        import httpx as _httpx
        from rediscover.ocr.adapters.lemonade_vision import (
            rescue_transcribe_page_lemonade,
            transcribe_page_lemonade,
        )

        try:
            dl_models = router.list_downloaded_models()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Lemonade Server unreachable: {exc}")

        vis_ids = [m["id"] for m in dl_models if "vision" in (m.get("labels") or [])]
        if not vis_ids:
            raise HTTPException(status_code=400, detail="No vision-capable models are downloaded on Lemonade Server.")

        chosen = (req.model or "").strip() or None
        if chosen and chosen not in vis_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{chosen}' is text-only (no 'vision' capability). "
                    f"Switch the top Lemonade selector to a 👁 vision model, e.g.: {', '.join(vis_ids[:6])}"
                ),
            )
        if not chosen:
            chosen = router.pick_best_model(role="vision")

        tmp_path: Path | None = None
        try:
            if req.local_path:
                scans_root = (data_root / "scans").resolve()
                img_path = (scans_root / req.local_path).resolve()
                try:
                    img_path.relative_to(scans_root)
                except ValueError:
                    raise HTTPException(status_code=400, detail="Invalid local scan path")
                if not img_path.exists():
                    raise HTTPException(status_code=404, detail="Local scan image not found")
            elif req.image_url:
                url = req.image_url.strip()
                if url.startswith("/api/scans/image?path="):
                    rel = url.split("path=", 1)[1]
                    from urllib.parse import unquote
                    scans_root = (data_root / "scans").resolve()
                    img_path = (scans_root / unquote(rel)).resolve()
                    img_path.relative_to(scans_root)
                elif url.startswith("http://") or url.startswith("https://"):
                    with _httpx.Client(timeout=45.0, follow_redirects=True) as client:
                        resp = client.get(url)
                        resp.raise_for_status()
                        content = resp.content
                    fd, tname = tempfile.mkstemp(suffix=".jpg", prefix="rediscover_vlm_")
                    import os as _os
                    _os.close(fd)
                    tmp_path = Path(tname)
                    tmp_path.write_bytes(content)
                    img_path = tmp_path
                else:
                    raise HTTPException(status_code=400, detail="Provide a valid local_path or http(s) image_url")
            else:
                raise HTTPException(status_code=400, detail="Provide either local_path or image_url")

            if req.hail_mary:
                page, rescue_meta = rescue_transcribe_page_lemonade(
                    image_path=img_path,
                    page_num=1,
                    router=router,
                    model=chosen,
                    language_hint=req.language_hint or "premodern Arabic or Judaeo-Arabic manuscript",
                    metadata_hint=req.metadata_hint or None,
                    auto_rotate=req.auto_rotate,
                    force_rotation_deg=req.force_rotation_deg,
                    dual_view=req.dual_view,
                    allow_tiled_escalation=True,
                )
            else:
                page = transcribe_page_lemonade(
                    image_path=img_path,
                    page_num=1,
                    router=router,
                    model=chosen,
                    language_hint=req.language_hint or "premodern Arabic or Judaeo-Arabic manuscript",
                    preprocess_recipe="bg_div_red_clahe" if req.dual_view else "raw",
                    dual_view=req.dual_view,
                    auto_rotate=req.auto_rotate,
                    force_rotation_deg=req.force_rotation_deg,
                    metadata_hint=req.metadata_hint or None,
                )
                rescue_meta = {
                    "selected_stage": "single_pass",
                    "rotation_deg": int(req.force_rotation_deg or 0) % 360,
                    "dual_view": req.dual_view,
                    "used_metadata_hint": bool(req.metadata_hint),
                }
            return {
                "model_used": page.model_used or chosen,
                "confidence": page.confidence,
                "damaged": page.damaged_flag,
                "damage_notes": page.damage_notes,
                "lines": [ln.text for ln in page.lines],
                "full_text": page.text,
                "translation": page.translation,
                "rescue_meta": rescue_meta,
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Lemonade Vision OCR failed: {exc}")
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    @app.post("/api/ocr/restore-lacuna")
    def api_ocr_restore_lacuna(req: LacunaRestoreRequest) -> dict[str, Any]:
        """Ground-truth constrained torn-edge lacuna restoration (human-transcribed corpora ONLY)."""
        from rediscover.core.lacuna import get_ground_truth_lacuna_index

        idx = get_ground_truth_lacuna_index(data_root)
        if req.text.strip():
            return idx.restore_text_lacunae(
                req.text,
                script=req.script,
                region=req.region,
                date_ce=req.date_ce,
                genre=req.genre,
                verso_text=req.verso_text,
                top_k=req.top_k,
            )
        return idx.restore_lacuna(
            left_context=req.left_context,
            visible_prefix=req.visible_prefix,
            visible_suffix=req.visible_suffix,
            right_context=req.right_context,
            script=req.script,
            region=req.region,
            date_ce=req.date_ce,
            genre=req.genre,
            verso_text=req.verso_text,
            min_missing_chars=req.min_missing_chars,
            max_missing_chars=req.max_missing_chars,
            top_k=req.top_k,
        )

    @app.post("/api/scans/fetch-batch")
    def api_scans_fetch_batch(req: FragmentBatchFetchRequest) -> dict[str, Any]:
        """Download a batch of real Cairo Genizah open IIIF fragments into `data/scans/`."""
        from rediscover.core.joins import fetch_pgp_fragment_batch

        return fetch_pgp_fragment_batch(
            data_root=data_root,
            preset=req.preset,
            box_prefix=req.box_prefix,
            count=req.count,
            max_pages_per_frag=req.max_pages_per_frag,
        )

    @app.post("/api/scans/cluster-joins")
    def api_scans_cluster_joins(req: FragmentClusterRequest) -> dict[str, Any]:
        """Cluster manuscript fragments by scribal hand, parchment chemistry, scroll state, and torn edges."""
        import json as _json
        from rediscover.core.joins import cluster_fragments, extract_fragment_fingerprint_cached

        scans_root = (data_root / "scans").resolve()
        pf = (req.pool_filter or "all").strip().lower()
        targets: list[tuple[str, str, Path, dict[str, Any]]] = []

        def _load_meta(folder: Path) -> dict[str, Any]:
            mp = folder / "fragment_meta.json"
            if mp.exists():
                try:
                    return _json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    return {}
            return {}

        if req.local_paths:
            for rel in req.local_paths:
                p = (scans_root / rel).resolve()
                try:
                    p.relative_to(scans_root)
                except ValueError:
                    continue
                if p.exists() and p.is_file():
                    targets.append((rel, p.parent.name, p, _load_meta(p.parent)))
        elif scans_root.exists():
            for sub in sorted(scans_root.iterdir()):
                if not sub.is_dir():
                    continue
                meta = _load_meta(sub)
                sub_preset = str(meta.get("preset") or "").lower()
                if pf != "all":
                    if pf == "known_joins" and not (sub.name.startswith("join_") or sub_preset == "known_joins"):
                        continue
                    elif pf == "medical_recipes" and not (sub.name.startswith("med_") or sub_preset == "medical_recipes"):
                        continue
                    elif pf == "same_box" and not (sub.name.startswith("box_") or sub_preset == "same_box"):
                        continue
                    elif pf == "unclassified" and not (sub.name.startswith("unclass_") or sub_preset == "unclassified"):
                        continue
                for img in sorted(sub.glob("*")):
                    if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}:
                        rel = f"{sub.name}/{img.name}"
                        targets.append((rel, sub.name, img, meta))

        fps = []
        url_map: dict[str, str] = {}
        meta_map: dict[str, dict[str, Any]] = {}
        for rel, label, p, meta in targets[:500]:
            try:
                fp = extract_fragment_fingerprint_cached(p, frag_id=rel, label=label)
                fps.append(fp)
                url_map[rel] = f"/api/scans/image?path={rel}"
                meta_map[rel] = meta
            except Exception:
                continue

        res = cluster_fragments(
            fps,
            similarity_threshold=float(req.similarity_threshold),
            top_joins=int(req.top_joins),
        )
        for c in res.get("clusters", []):
            for m in c.get("members", []):
                mm = meta_map.get(m["frag_id"], {})
                m["image_url"] = url_map.get(m["frag_id"], "")
                m["shelfmark"] = mm.get("shelfmark") or m["frag_id"]
                m["join_group_id"] = mm.get("join_group_id") or ""
                m["pgpid"] = mm.get("pgpid") or ""
        for jc in res.get("join_candidates", []):
            ma = meta_map.get(jc["frag_a"], {})
            mb = meta_map.get(jc["frag_b"], {})
            jc["image_url_a"] = url_map.get(jc["frag_a"], "")
            jc["image_url_b"] = url_map.get(jc["frag_b"], "")
            jc["shelfmark_a"] = ma.get("shelfmark") or jc["frag_a"]
            jc["shelfmark_b"] = mb.get("shelfmark") or jc["frag_b"]
            ga, gb = ma.get("join_group_id") or "", mb.get("join_group_id") or ""
            jc["known_join_verified"] = bool(ga and gb and ga == gb)
        return res

    _base_text_matchers: dict[str, Any] = {}

    @app.post("/api/scans/match-base-text")
    def api_scans_match_base_text(req: BaseTextMatchRequest) -> dict[str, Any]:
        """Match partial/noisy fragment text against primary treatises to identify base texts & link corners."""
        from rediscover.core.joins import BaseTextMatcher

        dom = req.domain or "arabic_premodern"
        matcher = _base_text_matchers.get(dom)
        if matcher is None:
            matcher = BaseTextMatcher(shingle_k=5)
            matcher.load_from_rediscover_db(data_root / "rediscover.db", domain=dom, max_passages=6000)
            _base_text_matchers[dom] = matcher

        out: dict[str, Any] = {
            "domain": dom,
            "indexed_passages": len(matcher.passages),
            "matches": [],
            "fragment_links": [],
        }
        if req.text.strip():
            out["matches"] = matcher.match_fragment(req.text, top_k=req.top_k)
        if req.fragments:
            out["per_fragment"] = {
                fid: matcher.match_fragment(txt, top_k=3)
                for fid, txt in req.fragments.items()
                if (txt or "").strip()
            }
            out["fragment_links"] = matcher.find_base_text_joins(
                req.fragments,
                max_seq_gap=req.max_seq_gap,
            )
        return out

    @app.post("/api/translate")
    def api_translate(req: TranslateRequest) -> dict[str, Any]:
        try:
            hints = store.get_passage_glossary_hints(req.passage_id, req.domain) if req.passage_id is not None else []
            res = translate_passage(
                router=router,
                arabic_text=req.arabic_text,
                target_term=req.target_term,
                model=req.model or None,
                provider=req.provider,
                domain=req.domain,
                glossary_hints=hints,
            )
            if req.cluster_id is not None and req.occ_id is not None and res.get("english"):
                try:
                    store.save_occurrence_translation(req.cluster_id, req.occ_id, res["english"])
                except Exception:
                    pass
            links, terms = store.resolve_english_crosslinks_for_passage(
                english_text=res["english"],
                domain=req.domain,
                passage_id=req.passage_id,
                exclude_cluster_id=req.exclude_cluster_id,
            )
            return {**res, "english_links": links, "crosslink_terms": terms}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Translation failed: {exc}")

    @app.get("/api/search")
    def api_search(
        active_domain: str = Query(domain, alias="domain"),
        q: str = Query(..., min_length=2),
        limit: int = Query(25, ge=1, le=100),
    ) -> list[dict[str, Any]]:
        return store.search_passages(q, domain=active_domain, limit=limit)

    @app.get("/api/dictionaries/stats")
    def api_dict_stats(active_domain: str = Query(domain, alias="domain")) -> dict[str, Any]:
        counts = {
            r["dict_status"]: int(r["n"])
            for r in store.conn.execute(
                "SELECT dict_status, COUNT(*) AS n FROM clusters WHERE domain = ? AND near_known_flag = 0 GROUP BY dict_status",
                (active_domain,),
            ).fetchall()
        }
        if active_domain in {"greek_ancient", "latin_medieval", "sanskrit_ayurveda"}:
            return {**_dict_index_for(active_domain).stats(), "cluster_status_counts": counts}
        return {**dict_index.stats(), "cluster_status_counts": counts}

    @app.post("/api/dictionaries/sync")
    def api_dict_sync(active_domain: str = Query(domain, alias="domain")) -> dict[str, Any]:
        return job_manager.enqueue(
            "dict_sync",
            f"Sync official dictionaries ({active_domain})",
            {"domain": active_domain},
            domain=active_domain,
        )

    @app.get("/api/lexicon/audit/status")
    def api_lexicon_audit_status(active_domain: str = Query(domain, alias="domain")) -> dict[str, Any]:
        from rediscover.core.exporter import classify_ai_model_tier
        from rediscover.core.lexicon_audit import get_audit_summary

        dom_arg = None if active_domain in ("", "all", "__all__") else active_domain
        res = get_audit_summary(audit_db_path, domain=dom_arg)
        tier_counts: dict[str, int] = {"dense_verified": 0, "lightweight_moe_triage": 0, "standard_local": 0}
        try:
            if dom_arg:
                q_rows = store.conn.execute(
                    "SELECT d.model_used, COUNT(*) FROM dossiers d JOIN clusters c ON c.cluster_id = d.cluster_id WHERE c.domain = ? GROUP BY d.model_used",
                    (dom_arg,),
                ).fetchall()
            else:
                q_rows = store.conn.execute("SELECT model_used, COUNT(*) FROM dossiers GROUP BY model_used").fetchall()
            for m_used, cnt in q_rows:
                tk = classify_ai_model_tier(m_used)
                if tk != "none":
                    tier_counts[tk] = tier_counts.get(tk, 0) + int(cnt)
        except Exception:
            pass
        res["model_tiers"] = tier_counts
        return res

    @app.post("/api/lexicon/audit/run")
    def api_lexicon_audit_run(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        dom = str(payload.get("domain") or domain).strip() or "all"
        model = payload.get("model") or None
        max_items = int(payload.get("max_items_per_domain", 60) or 60)
        batch_size = int(payload.get("batch_size", 6) or 6)
        return job_manager.enqueue(
            "lexicon_audit",
            f"Lexicon Audit & Sense-Shift Check ({dom} · {model or 'default'})",
            {
                "domain": dom,
                "model": model,
                "batch_size": batch_size,
                "max_items_per_domain": max_items,
                "run_tier0": bool(payload.get("run_tier0", False)),
                "run_tier1_embed": bool(payload.get("run_tier1_embed", False)),
                "run_tier2_llm": bool(payload.get("run_tier2_llm", True)),
                "run_tier3_web": bool(payload.get("run_tier3_web", False)),
            },
            domain=dom if dom != "all" else domain,
        )

    @app.post("/api/lexicon/audit/refresh-errors")
    def api_lexicon_audit_refresh_errors(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        dom = str(payload.get("domain") or domain).strip() or "all"
        model = payload.get("model") or None
        limit = int(payload.get("limit", 100) or 100)
        return job_manager.enqueue(
            "reanalyze_dossier_errors",
            f"Re-Research Flagged Dossier Errors ({dom} · {model or 'default'})",
            {"domain": dom, "model": model, "limit": limit},
            domain=dom if dom != "all" else domain,
        )

    @app.post("/api/lexicon/online/batch")
    def api_lexicon_online_batch(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        dom = str(payload.get("domain") or domain).strip() or "all"
        limit_per = int(payload.get("limit_per_domain", 50) or 50)
        only_unchecked = bool(payload.get("only_unchecked", True))
        return job_manager.enqueue(
            "online_dict_batch",
            f"Online Dictionary Batch Check ({dom} · up to {limit_per}/domain)",
            {"domain": dom, "limit_per_domain": limit_per, "only_unchecked": only_unchecked},
            domain=dom if dom != "all" else domain,
        )

    @app.post("/api/clusters/{cluster_id}/online-lookup")
    def api_cluster_online_lookup(
        cluster_id: int,
        payload: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        from rediscover.core.lexicon_audit import lookup_word_online

        detail = store.cluster_detail(cluster_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Cluster not found")
        raw_surfs = [str(o.get("surface_form") or "") for o in (detail.get("occurrences") or [])[:10] if o.get("surface_form")]
        return lookup_word_online(
            audit_db_path=audit_db_path,
            domain=detail["domain"],
            canonical_form=detail["canonical_form"],
            cluster_id=cluster_id,
            romanized=detail.get("romanized", ""),
            raw_surface_forms=raw_surfs,
            force_refresh=bool(payload.get("force_refresh", False)),
            rediscover_db_path=db_p,
        )

    @app.post("/api/clusters/{cluster_id}/mark-external")
    def api_cluster_mark_external(
        cluster_id: int,
        payload: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        from rediscover.core.lexicon_audit import mark_cluster_found_externally

        src_name = str(payload.get("source_name") or "").strip()
        if not src_name:
            raise HTTPException(status_code=400, detail="source_name is required")
        try:
            return mark_cluster_found_externally(
                audit_db_path=audit_db_path,
                rediscover_db_path=db_p,
                cluster_id=cluster_id,
                source_name=src_name,
                url=str(payload.get("url") or ""),
                note=str(payload.get("note") or ""),
                meaning_relation=str(payload.get("meaning_relation") or "same_meaning"),
                sync_cluster_status=bool(payload.get("sync_cluster_status", True)),
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.delete("/api/clusters/{cluster_id}/mark-external")
    def api_cluster_unmark_external(cluster_id: int) -> dict[str, Any]:
        from rediscover.core.lexicon_audit import unmark_cluster_found_externally

        return unmark_cluster_found_externally(
            audit_db_path=audit_db_path,
            rediscover_db_path=db_p,
            cluster_id=cluster_id,
        )

    @app.get("/api/jobs")
    def api_list_jobs(
        active_domain: str | None = Query(None, alias="domain"),
        limit: int = Query(40, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        return job_manager.list_jobs(domain=active_domain, limit=limit)

    @app.post("/api/jobs")
    def api_enqueue_job(req: EnqueueJobRequest) -> dict[str, Any]:
        return job_manager.enqueue(
            job_type=req.job_type,
            title=req.title,
            payload={"domain": req.domain, **req.payload},
            domain=req.domain,
        )

    @app.get("/api/batch/preview")
    def api_batch_preview(
        mode: str = Query("unanalyzed"),
        active_domain: str = Query(domain, alias="domain"),
        dict_status: str | None = Query("unattested"),
        scope: str = Query("mysteries"),
        target_model: str | None = Query(None),
        only_different_model: bool = Query(True),
        skip_human_verified: bool = Query(True),
    ) -> dict[str, Any]:
        """Preview exact target counts before queuing a full-auto research or re-research run."""
        dom_arg = None if active_domain in ("", "all", "__all__") else active_domain
        if mode == "stale":
            stale = compute_batch_staleness(store, domain=dom_arg, limit=None)
            items = stale.get("items") or []
            return {
                "mode": "stale",
                "domain": active_domain,
                "count": len(items),
                "total_dossiers": stale.get("total_dossiers", 0),
                "sample": [
                    {
                        "cluster_id": it["cluster_id"],
                        "romanized": it["romanized"],
                        "domain": it["domain"],
                        "model_used": it.get("model_used") or "",
                        "reasons": it.get("reasons") or [],
                    }
                    for it in items[:6]
                ],
            }
        try:
            rows = store.select_clusters_for_auto_batch(
                mode=mode,
                domain=dom_arg,
                dict_status=dict_status or None,
                scope=scope,
                target_model=target_model or None,
                only_different_model=only_different_model,
                skip_human_verified=skip_human_verified,
                exclude_near_known=True,
                limit=None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        models_seen: dict[str, int] = {}
        for r in rows:
            m = str(r.get("model_used") or "")
            if m:
                models_seen[m] = models_seen.get(m, 0) + 1
        return {
            "mode": mode,
            "domain": active_domain,
            "scope": scope if mode == "reanalyze_cohort" else (dict_status or "all"),
            "count": len(rows),
            "models_breakdown": models_seen,
            "sample": [
                {
                    "cluster_id": r["cluster_id"],
                    "romanized": r["romanized"],
                    "domain": r["domain"],
                    "model_used": r.get("model_used") or "",
                    "doc_count": r["doc_count"],
                }
                for r in rows[:6]
            ],
        }

    @app.post("/api/jobs/{job_id}/pause")
    def api_pause_job(job_id: int) -> dict[str, Any]:
        job = job_manager.pause(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/jobs/{job_id}/resume")
    def api_resume_job(job_id: int) -> dict[str, Any]:
        job = job_manager.resume(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: int) -> dict[str, Any]:
        job = job_manager.cancel(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/jobs/stream")
    def api_jobs_stream() -> StreamingResponse:
        def _gen():
            q = job_manager.subscribe()
            try:
                yield f"data: {json.dumps({'event': 'connected', 'jobs': job_manager.list_jobs(limit=25)})}\n\n"
                while True:
                    try:
                        ev = q.get(timeout=15.0)
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    except _queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                job_manager.unsubscribe(q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/api/manuscripts")
    def api_manuscripts(
        active_domain: str = Query(domain, alias="domain"),
        scope: str = Query("not_in_dicts"),
        sort: str = Query("closest"),
        source_type: str | None = Query(None),
        discipline: str | None = Query(None),
        q: str | None = Query(None),
        limit: int = Query(80, ge=1, le=300),
    ) -> dict[str, Any]:
        return list_manuscript_progress(
            store=store,
            domain=active_domain,
            scope=scope,
            sort=sort,
            source_type=source_type or None,
            discipline=discipline or None,
            search=q or None,
            limit=limit,
        )

    @app.get("/api/manuscripts/catalog")
    def api_manuscripts_catalog(
        active_domain: str = Query(domain, alias="domain"),
        discipline: str | None = Query(None),
        source_type: str | None = Query(None),
        region: str | None = Query(None),
        author_id: str | None = Query(None),
        has_iiif: bool = Query(False),
        has_translations: bool = Query(False),
        q: str | None = Query(None),
        sort: str = Query("date_asc"),
        page: int = Query(1, ge=1),
        page_size: int = Query(40, ge=10, le=150),
    ) -> dict[str, Any]:
        return list_manuscript_catalog(
            store=store,
            domain=active_domain,
            discipline=discipline or None,
            source_type=source_type or None,
            region=region or None,
            author_id=author_id or None,
            has_iiif=has_iiif,
            has_translations=has_translations,
            search=q or None,
            sort=sort,
            page=page,
            page_size=page_size,
        )

    @app.get("/api/authors/network")
    def api_authors_network(
        active_domain: str = Query(domain, alias="domain"),
        refresh: bool = Query(False),
    ) -> dict[str, Any]:
        return build_author_citation_network(store, domain=active_domain, force=refresh)

    @app.get("/api/authors/detail")
    def api_author_detail(
        active_domain: str = Query(domain, alias="domain"),
        author_id: str = Query(...),
    ) -> dict[str, Any]:
        try:
            return get_author_profile(store, domain=active_domain, author_id=author_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/manuscripts/detail")
    def api_manuscript_detail(
        doc_id: str = Query(...),
        scope: str = Query("not_in_dicts"),
        limit_words: int = Query(80, ge=5, le=250),
        limit_hotspots: int = Query(15, ge=1, le=50),
    ) -> dict[str, Any]:
        try:
            return get_manuscript_workbench(
                store=store,
                doc_id=doc_id,
                scope=scope,
                limit_words=limit_words,
                limit_hotspots=limit_hotspots,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/manuscripts/reader")
    def api_manuscript_reader(
        doc_id: str = Query(...),
        page: int = Query(1, ge=1),
        page_size: int = Query(10, ge=1, le=30),
        only_untranslated: bool = Query(False),
    ) -> dict[str, Any]:
        try:
            return get_manuscript_reader_page(
                store=store,
                doc_id=doc_id,
                page=page,
                page_size=page_size,
                only_untranslated=only_untranslated,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/manuscripts/translate-passage")
    def api_manuscript_translate_passage(req: TranslateDocPassageRequest) -> dict[str, Any]:
        row = store.conn.execute(
            """
            SELECT p.passage_id, p.seq_idx, p.raw_text, d.domain
            FROM passages p JOIN documents d ON d.doc_id = p.doc_id
            WHERE p.doc_id = ? AND p.seq_idx = ?
            """,
            (req.doc_id, req.seq_idx),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Passage not found")
        dom = str(row["domain"])
        try:
            hints = store.get_passage_glossary_hints(int(row["passage_id"]), dom)
            res = translate_passage(
                router=router,
                arabic_text=str(row["raw_text"] or "")[:3200],
                target_term=None,
                model=req.model or None,
                provider="lemonade",
                domain=dom,
                glossary_hints=hints,
            )
            notes = {"hints_used": res.get("hints_used") or [], "disagreements": res.get("disagreements") or []}
            saved = store.save_passage_translation(
                domain=dom,
                doc_id=req.doc_id,
                seq_idx=int(row["seq_idx"]),
                english=res["english"],
                model_used=res.get("model_used") or (req.model or ""),
                notes=notes,
            )
            links, terms = store.resolve_english_crosslinks_for_passage(
                english_text=res["english"],
                domain=dom,
                passage_id=int(row["passage_id"]),
            )
            return {
                **saved,
                "passage_id": int(row["passage_id"]),
                "hints_used": notes["hints_used"],
                "disagreements": notes["disagreements"],
                "english_links": links,
                "crosslink_terms": terms,
            }
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Passage translation failed: {exc}")

    @app.get("/api/manuscripts/translation-export")
    def api_manuscript_translation_export(doc_id: str = Query(...)) -> dict[str, Any]:
        try:
            md = render_bilingual_manuscript_markdown(store, doc_id)
            return {"doc_id": doc_id, "markdown": md}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ------------------------------------------------- Scan Sifter (untranscribed IIIF discovery)
    @app.get("/api/sifter/deck")
    def api_sifter_deck(
        deck: str = Query("unclassified"),
        language: str = Query(""),
        unreviewed_only: bool = Query(True),
        q: str = Query(""),
        limit: int = Query(30, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        try:
            return get_sifter_deck(
                store=store,
                data_root=data_root,
                deck=deck,
                language=language,
                unreviewed_only=unreviewed_only,
                search=q,
                limit=limit,
                offset=offset,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Sifter deck error: {exc}")

    @app.post("/api/sifter/classify")
    def api_sifter_classify(req: ScanClassifyRequest) -> dict[str, Any]:
        allowed = {
            "medical_recipe",
            "cooking_food",
            "alchemy_chemistry",
            "craft_dye_metal",
            "drug_list",
            "interesting_mystery",
            "non_medical",
            "damaged_unreadable",
        }
        if req.verdict not in allowed:
            raise HTTPException(status_code=400, detail=f"Invalid verdict; expected one of {sorted(allowed)}")
        saved = store.save_scan_classification(
            scan_id=req.scan_id,
            verdict=req.verdict,
            source=req.source,
            title=req.title,
            shelfmark=req.shelfmark,
            manifest_url=req.manifest_url,
            languages=req.languages,
            orig_type=req.orig_type,
            script_guess=req.script_guess,
            ai_category=req.ai_category,
            ai_summary=req.ai_summary,
            ai_model=req.ai_model,
            note=req.note,
            queued_for_ocr=req.queued_for_ocr,
        )
        return {"saved": saved, "stats": store.get_scan_classification_stats()}

    @app.post("/api/sifter/ai-tag")
    def api_sifter_ai_tag(req: ScanAiTagRequest) -> dict[str, Any]:
        try:
            return classify_scan_with_vision(
                image_url=req.image_url,
                router=router,
                model=req.model or None,
                metadata_hint=req.metadata_hint or None,
                auto_rotate=req.auto_rotate,
                dual_view=req.dual_view,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Vision classification failed: {exc}")

    @app.get("/api/procedures/families")
    def api_procedure_families(
        active_domain: str = Query(domain, alias="domain"),
        category: str | None = Query(None),
        discipline: str | None = Query(None),
        tier: str | None = Query(None),
        cross_discipline_only: bool = Query(False),
        has_substitutions: bool = Query(False),
        min_variants: int = Query(2, ge=2, le=20),
        q: str = Query(""),
        limit: int = Query(80, ge=5, le=250),
        force: bool = Query(False),
    ) -> dict[str, Any]:
        idx = build_procedure_index(store, domain=active_domain, force=force)
        fams = idx["families"]
        if category:
            fams = [f for f in fams if f["category"] == category or category in (f.get("categories") or [])]
        if discipline:
            fams = [f for f in fams if discipline in (f.get("disciplines") or [])]
        if tier:
            fams = [f for f in fams if f.get("match_tier") == tier]
        if cross_discipline_only:
            fams = [f for f in fams if f.get("is_cross_discipline")]
        if has_substitutions:
            fams = [f for f in fams if f.get("has_substitutions")]
        if min_variants > 2:
            fams = [f for f in fams if int(f.get("variant_count", 0)) >= min_variants]
        ql = q.strip().lower()
        if ql:
            fams = [
                f for f in fams
                if ql in (f.get("label") or "").lower()
                or any(ql in str(m).lower() for m in (f.get("core_materials") or []))
                or any(
                    ql in (v.get("doc_title") or "").lower()
                    or ql in (v.get("doc_id") or "").lower()
                    or ql in (v.get("title") or "").lower()
                    or ql in (v.get("snippet") or "").lower()
                    for v in (f.get("variants") or [])
                )
            ]
        # Strip full variant snippets on list view? Keep compact summary + full variants (capped cleanly)
        return {
            "domain": active_domain,
            "total_extracted": idx["total_extracted"],
            "total_families": idx["family_count"],
            "filtered_families": len(fams),
            "cross_discipline_families": idx["cross_discipline_families"],
            "category_counts": idx["category_counts"],
            "categories": idx["categories"],
            "curation_stats": store.get_procedure_curation_stats(active_domain),
            "families": fams[:limit],
        }

    @app.get("/api/procedures/diff")
    def api_procedure_pair_diff(
        proc_a: str = Query(..., description="First proc_id (doc_id:seq_idx)"),
        proc_b: str = Query(..., description="Second proc_id (doc_id:seq_idx)"),
        active_domain: str = Query(domain, alias="domain"),
    ) -> dict[str, Any]:
        from rediscover.core.procedures import compute_protocol_pair_diff

        idx = build_procedure_index(store, domain=active_domain)
        by_pid = {p["proc_id"]: p for p in idx.get("procedures", [])}
        va = by_pid.get(proc_a)
        vb = by_pid.get(proc_b)
        if not va or not vb:
            raise HTTPException(status_code=404, detail="One or both proc_ids not found in domain procedure index.")
        return {"domain": active_domain, "diff": compute_protocol_pair_diff(va, vb)}

    @app.get("/api/procedures/family/{family_id}")
    def api_procedure_family_detail(
        family_id: int,
        active_domain: str = Query(domain, alias="domain"),
    ) -> dict[str, Any]:
        idx = build_procedure_index(store, domain=active_domain)
        fam = next((f for f in idx["families"] if f["family_id"] == family_id), None)
        if not fam:
            raise HTTPException(status_code=404, detail=f"Procedure family #{family_id} not found")
        curations = store.list_procedure_curations(active_domain)
        enriched = dict(fam)
        enriched["variants"] = [
            {**v, "curation": curations.get(v["proc_id"])}
            for v in fam.get("variants", [])
        ]
        return {"domain": active_domain, "family": enriched}

    @app.post("/api/procedures/family/{family_id}/analyze")
    def api_procedure_family_analyze(
        family_id: int,
        req: ProcedureFamilyAnalyzeRequest,
    ) -> dict[str, Any]:
        try:
            return analyze_procedure_family_evolution(
                store=store,
                router=router,
                domain=req.domain,
                family_id=family_id,
                model=req.model,
                include_skeptic=req.include_skeptic,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Evolution analysis failed: {exc}") from exc

    @app.post("/api/procedures/family/{family_id}/skeptic")
    def api_procedure_family_skeptic(
        family_id: int,
        req: ProcedureFamilyAnalyzeRequest,
    ) -> dict[str, Any]:
        try:
            return critique_procedure_family_evolution(
                store=store,
                router=router,
                domain=req.domain,
                family_id=family_id,
                model=req.model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Skeptic audit failed: {exc}") from exc

    @app.post("/api/procedures/extract-llm")
    def api_procedures_extract_llm(req: ProcedureExtractLLMRequest) -> dict[str, Any]:
        txt = (req.text or "").strip()
        did = (req.doc_id or "").strip()
        dtitle = (req.doc_title or "").strip()
        sq = int(req.seq_idx or 0)
        pid = req.passage_id
        if not txt and pid is not None:
            prow = store.conn.execute(
                "SELECT p.raw_text, p.doc_id, p.seq_idx, d.title AS doc_title FROM passages p LEFT JOIN documents d ON d.doc_id = p.doc_id WHERE p.passage_id = ?",
                (int(pid),),
            ).fetchone()
            if prow:
                txt = str(prow["raw_text"] or "")
                did = did or str(prow["doc_id"] or "")
                dtitle = dtitle or str(prow["doc_title"] or did)
                sq = int(prow["seq_idx"])
        elif not txt and did:
            prow = store.conn.execute(
                "SELECT p.passage_id, p.raw_text, d.title AS doc_title FROM passages p LEFT JOIN documents d ON d.doc_id = p.doc_id WHERE p.doc_id = ? AND p.seq_idx = ?",
                (did, sq),
            ).fetchone()
            if prow:
                txt = str(prow["raw_text"] or "")
                pid = int(prow["passage_id"])
                dtitle = dtitle or str(prow["doc_title"] or did)
        if not txt:
            raise HTTPException(status_code=400, detail="Provide passage text, passage_id, or doc_id + seq_idx")
        try:
            return extract_structured_procedures(
                router=router,
                text=txt,
                domain=req.domain,
                doc_id=did,
                doc_title=dtitle,
                seq_idx=sq,
                passage_id=pid,
                model=req.model,
                store=store,
                persist=req.persist,
                lens=req.lens,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LLM procedure extraction failed: {exc}") from exc

    @app.get("/api/procedures/extracted")
    def api_procedures_extracted_list(
        active_domain: str = Query(domain, alias="domain"),
        doc_id: str | None = Query(None),
        category: str | None = Query(None),
        q: str = Query(""),
        limit: int = Query(80, ge=5, le=250),
    ) -> dict[str, Any]:
        return store.list_extracted_procedures(
            domain=active_domain,
            doc_id=doc_id or None,
            category=category or None,
            q=q,
            limit=limit,
        )

    @app.delete("/api/procedures/extracted")
    def api_procedures_extracted_delete(
        active_domain: str = Query(domain, alias="domain"),
        doc_id: str = Query(...),
        seq_idx: int = Query(...),
        proc_idx: int = Query(0),
    ) -> dict[str, Any]:
        ok = store.delete_extracted_procedure(active_domain, doc_id, seq_idx, proc_idx)
        return {"deleted": ok}

    @app.get("/api/procedures/sifter")
    def api_procedure_sifter(
        active_domain: str = Query(domain, alias="domain"),
        category: str | None = Query(None),
        discipline: str | None = Query(None),
        only_unreviewed: bool = Query(False),
        only_in_family: bool = Query(False),
        verdict: str | None = Query(None),
        q: str = Query(""),
        page: int = Query(1, ge=1),
        page_size: int = Query(25, ge=5, le=100),
    ) -> dict[str, Any]:
        idx = build_procedure_index(store, domain=active_domain)
        curations = store.list_procedure_curations(active_domain)
        items = []
        ql = q.strip().lower()
        for p in idx["procedures"]:
            cur = curations.get(p["proc_id"])
            eff_cat = (cur.get("custom_category") if cur else "") or p["category"]
            if category and eff_cat != category:
                continue
            if discipline and p.get("discipline") != discipline:
                continue
            if only_unreviewed and cur is not None:
                continue
            if only_in_family and not p.get("family_id"):
                continue
            if verdict and (not cur or cur.get("verdict") != verdict):
                continue
            if ql:
                hay = " ".join(
                    [
                        p.get("title", ""),
                        p.get("doc_title", ""),
                        p.get("doc_id", ""),
                        p.get("snippet", ""),
                        " ".join(p.get("material_labels") or []),
                        " ".join(p.get("ops") or []),
                    ]
                ).lower()
                if ql not in hay:
                    continue
            items.append({**p, "effective_category": eff_cat, "curation": cur})
        total = len(items)
        start = (page - 1) * page_size
        return {
            "domain": active_domain,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
            "categories": [dict(c) for c in PROCEDURE_CATEGORIES],
            "category_counts": idx["category_counts"],
            "curation_stats": store.get_procedure_curation_stats(active_domain),
            "items": items[start : start + page_size],
        }

    @app.post("/api/procedures/curate")
    def api_procedure_curate(req: ProcedureCurateRequest) -> dict[str, Any]:
        allowed = {"verified_recipe", "key_variant", "cross_craft_gem", "unrelated_lump", "false_positive"}
        if req.verdict not in allowed:
            raise HTTPException(status_code=400, detail=f"Invalid verdict: {req.verdict}")
        row = store.save_procedure_curation(
            domain=req.domain,
            proc_id=req.proc_id,
            verdict=req.verdict,
            doc_id=req.doc_id,
            seq_idx=req.seq_idx,
            custom_category=req.custom_category,
            title=req.title,
            note=req.note,
        )
        return {
            "saved": row,
            "curation_stats": store.get_procedure_curation_stats(req.domain),
        }

    @app.get("/api/procedures/similar")
    def api_procedure_similar(
        proc_id: str = Query(...),
        active_domain: str = Query(domain, alias="domain"),
    ) -> dict[str, Any]:
        idx = build_procedure_index(store, domain=active_domain)
        target = next((p for p in idx["procedures"] if p["proc_id"] == proc_id), None)
        if not target:
            raise HTTPException(status_code=404, detail=f"Procedure {proc_id} not found")
        fid = target.get("family_id")
        fam = next((f for f in idx["families"] if f["family_id"] == fid), None) if fid else None
        return {"domain": active_domain, "procedure": target, "family": fam}

    @app.get("/api/sifter/classified")
    def api_sifter_classified(
        verdict: str | None = Query(None),
        limit: int = Query(150, ge=1, le=500),
    ) -> dict[str, Any]:
        items = store.list_scan_classifications(verdict=verdict or None, limit=limit)
        return {"stats": store.get_scan_classification_stats(), "count": len(items), "items": items}

    @app.get("/api/hotspots")
    def api_hotspots(
        active_domain: str = Query(domain, alias="domain"),
        max_targets: int = Query(8, ge=2, le=20),
        scope: str = Query("not_in_dicts"),
    ) -> dict[str, Any]:
        return find_cooccurring_unknown_hotspots(
            store=store, domain=active_domain, max_targets=max_targets, scope=scope
        )

    @app.get("/api/research/plan")
    def api_propose_research(
        active_domain: str = Query(domain, alias="domain"),
        max_targets: int = Query(6, ge=2, le=20),
        strategy: str = Query("balanced"),
        doc_id: str | None = Query(None),
    ) -> dict[str, Any]:
        return propose_research_plan(
            store,
            syriac_index=syriac_index,
            domain=active_domain,
            max_targets=max_targets,
            strategy=strategy,
            doc_id=doc_id or None,
        )

    @app.post("/api/research/run")
    def api_run_research(req: ResearchRunRequest) -> dict[str, Any]:
        plan = req.plan or propose_research_plan(
            store,
            syriac_index=syriac_index,
            domain=req.domain,
            max_targets=req.max_targets,
            strategy=req.strategy,
            doc_id=req.doc_id or None,
        )
        label_extra = f" · {req.doc_id}" if req.doc_id else (f" · {req.strategy}" if req.strategy != "balanced" else "")
        return job_manager.enqueue(
            job_type="research_plan",
            title=f"Auto-Researcher ({plan['target_count']} targets{label_extra})",
            payload={
                "domain": req.domain,
                "plan": plan,
                "model": req.model,
                "run_llm": req.run_llm,
            },
            domain=req.domain,
        )

    @app.get("/api/research/reports")
    def api_list_reports() -> list[dict[str, Any]]:
        return list_research_reports(reports_dir)

    @app.get("/api/research/reports/{plan_id}")
    def api_get_report(plan_id: str) -> dict[str, Any]:
        safe = Path(plan_id).name
        jp = reports_dir / f"{safe}.json"
        mp = reports_dir / f"{safe}.md"
        if not jp.exists():
            raise HTTPException(status_code=404, detail="Research report not found")
        data = json.loads(jp.read_text(encoding="utf-8"))
        data["markdown"] = mp.read_text(encoding="utf-8") if mp.exists() else ""
        return data

    @app.get("/api/agent/disk")
    def api_agent_disk(
        min_free_gb: float = Query(20.0, ge=1.0),
        max_scan_cache_gb: float = Query(10.0, ge=0.5),
    ) -> dict[str, Any]:
        from rediscover.core.agentic_researcher import AgenticResearcher

        probe = AgenticResearcher(
            store=store,
            router=router,
            data_root=data_root,
            min_free_gb=min_free_gb,
            max_scan_cache_gb=max_scan_cache_gb,
        )
        return probe.check_disk_budget()

    @app.get("/api/agent/corpus-gaps")
    def api_agent_corpus_gaps(
        active_domain: str = Query(domain, alias="domain"),
        limit: int = Query(12, ge=2, le=30),
    ) -> dict[str, Any]:
        from rediscover.core.agentic_researcher import find_corpus_gaps

        return find_corpus_gaps(store, syriac_index=syriac_index, domain=active_domain, limit=limit)

    @app.get("/api/agent/playbooks")
    def api_agent_playbooks() -> dict[str, Any]:
        from rediscover.core.research_playbooks import (
            list_external_source_catalog,
            list_research_playbooks,
        )

        return {
            "playbooks": list_research_playbooks(data_root=data_root),
            "external_catalog": list_external_source_catalog(data_root=data_root),
        }

    @app.post("/api/agent/run")
    def api_agent_run(req: AgentRunRequest) -> dict[str, Any]:
        sk_tag = " + Skeptic" if req.enable_skeptic else ""
        fetch_tag = " [IIIF fetch ON]" if req.allow_fetch else ""
        short_goal = req.goal.strip()[:48]
        return job_manager.enqueue(
            job_type="agentic_research",
            title=f"🤖 Agentic [{req.playbook}]{sk_tag}{fetch_tag}: {short_goal}",
            payload={
                "domain": req.domain,
                "lens": req.lens,
                "playbook": req.playbook,
                "custom_instructions": req.custom_instructions,
                "goal": req.goal,
                "max_steps": req.max_steps,
                "allow_fetch": req.allow_fetch,
                "enable_skeptic": req.enable_skeptic,
                "min_free_gb": req.min_free_gb,
                "max_scan_cache_gb": req.max_scan_cache_gb,
                "max_fetches": req.max_fetches,
                "model": req.model,
            },
            domain=req.domain,
        )

    @app.get("/api/hypotheses")
    def api_list_hypotheses(
        active_domain: str | None = Query(None, alias="domain"),
        status: str | None = Query(None),
        limit: int = Query(60, ge=1, le=200),
    ) -> dict[str, Any]:
        return {
            "stats": store.hypothesis_stats(domain=active_domain or None),
            "items": store.list_hypotheses(domain=active_domain or None, status=status or None, limit=limit),
        }

    @app.post("/api/hypotheses/{hyp_id}/status")
    def api_update_hypothesis(hyp_id: str, req: HypothesisStatusRequest) -> dict[str, Any]:
        try:
            updated = store.update_hypothesis_status(
                hyp_id=hyp_id,
                status=req.status,
                note=req.note,
                human_verified=req.human_verified,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not updated:
            raise HTTPException(status_code=404, detail="Hypothesis not found")
        return {"hypothesis": updated, "stats": store.hypothesis_stats()}

    @app.delete("/api/hypotheses/{hyp_id}")
    def api_delete_hypothesis(hyp_id: str) -> dict[str, Any]:
        removed = store.delete_hypothesis(hyp_id)
        return {"removed": removed, "stats": store.hypothesis_stats()}

    @app.post("/api/export/fair")
    def api_export_fair(req: FairExportRequest) -> dict[str, Any]:
        return job_manager.enqueue(
            job_type="fair_export",
            title=f"FAIR Release Export ({req.domain} v{req.version})",
            payload={
                "domain": req.domain,
                "version": req.version,
                "max_tei_entries": req.max_tei_entries,
                "out_subdir": req.out_subdir,
            },
            domain=req.domain,
        )

    @app.get("/api/export/list")
    def api_list_exports() -> list[dict[str, Any]]:
        if not exports_dir.exists():
            return []
        out = []
        for d in sorted(exports_dir.iterdir(), reverse=True):
            if d.is_dir() and (d / "corpus_lock.json").exists():
                lock = json.loads((d / "corpus_lock.json").read_text(encoding="utf-8"))
                out.append(
                    {
                        "name": d.name,
                        "path": str(d.resolve()),
                        "domain": lock.get("domain"),
                        "version": lock.get("release_version"),
                        "generated_at": lock.get("generated_at"),
                        "files": sorted(f.name for f in d.iterdir() if f.is_file()),
                    }
                )
        return out

    return app
