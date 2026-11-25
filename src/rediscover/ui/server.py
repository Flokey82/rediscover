"""FastAPI backend for the Rediscover Multi-Domain Network, OCR Crop, RTL Concordance & Dossier Explorer."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import queue as _queue
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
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


class ProcedureCurateRequest(BaseModel):
    domain: str = "arabic_premodern"
    proc_id: str
    verdict: str  # verified_recipe | key_variant | cross_craft_gem | false_positive
    doc_id: str = ""
    seq_idx: int = 0
    custom_category: str = ""
    title: str = ""
    note: str = ""


class ProcedureFamilyAnalyzeRequest(BaseModel):
    domain: str = "arabic_premodern"
    model: str | None = None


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
    reports_dir = data_root / "research_reports"
    exports_dir = data_root / "exports"

    def _dict_index_for(dom: str) -> Any:
        if dom in {"greek_ancient", "latin_medieval"}:
            from rediscover.domains.classical_dictionaries import ClassicalDictionaryIndex

            fname = "official_dict_greek.json" if dom == "greek_ancient" else "official_dict_latin.json"
            return ClassicalDictionaryIndex(data_root / "vocabs" / fname, domain=dom)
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
        try:
            if not cids:
                # Auto-pick top unanalyzed unattested / mystery / bridge clusters
                limit = int(payload.get("limit", 8))
                dstat = payload.get("dict_status") or None
                rows = s_local.top_clusters(domain=dom, limit=limit * 3, exclude_near_known=True, dict_status=dstat)
                cids = [int(r["cluster_id"]) for r in rows if not r.get("english_gloss")][:limit]
            done = 0
            for idx, cid in enumerate(cids, 1):
                report((idx - 1) / max(1, len(cids)), f"[{idx}/{len(cids)}] Analyzing cluster #{cid} on Lemonade...")
                analyze_cluster(store=s_local, router=router, cluster_id=cid, model=model, include_embeddings=False)
                done += 1
        finally:
            s_local.close()
        return {"analyzed": done, "summary": f"Analyzed {done} clusters on Lemonade"}

    def _job_reanalyze_stale(payload: dict[str, Any], report) -> dict[str, Any]:
        dom = payload.get("domain") or None
        limit = int(payload.get("limit", 5))
        model = payload.get("model") or None
        s_local = RediscoverStore(db_p)
        try:
            stale = compute_batch_staleness(s_local, domain=dom, limit=limit)
            targets = stale.get("items") or []
            evolved = 0
            unchanged = 0
            for idx, item in enumerate(targets, 1):
                cid = int(item["cluster_id"])
                report((idx - 1) / max(1, len(targets)), f"[{idx}/{len(targets)}] Re-analyzing {item['romanized']} ({', '.join(item['reasons'][:2])})...")
                res = analyze_cluster(store=s_local, router=router, cluster_id=cid, model=model, include_embeddings=False, judge_evolution=True)
                ev = res.get("evolution") or {}
                if ev.get("archived_old"):
                    evolved += 1
                else:
                    unchanged += 1
        finally:
            s_local.close()
        return {
            "reanalyzed": len(targets),
            "evolved": evolved,
            "rephrasing_discarded": unchanged,
            "summary": f"Re-analyzed {len(targets)} stale dossiers: {evolved} evolved (old kept), {unchanged} unchanged phrasing (old discarded)",
        }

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
        kmodel = str(payload.get("kraken_model") or "/home/frohrweck/kraken-models/muharaf_rec_best.mlmodel")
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
            width = int(payload.get("width", 1600))
            report(0.08, f"Downloading {max_p} folio(s) from IIIF -> {images_dir.name}...")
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
                else f"WSL2 Kraken HTR [{kinfo['label']}]"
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

    job_manager = JobManager(
        db_p,
        handlers={
            "dict_sync": _job_dict_sync,
            "analyze_batch": _job_analyze_batch,
            "reanalyze_stale": _job_reanalyze_stale,
            "translate_manuscript": _job_translate_manuscript,
            "fetch_iiif": _job_fetch_iiif,
            "ocr_kraken": _job_ocr_kraken,
            "iiif_ocr_ingest": _job_iiif_ocr_ingest,
            "research_plan": _job_research_plan,
            "fair_export": _job_fair_export,
            "publish_site": _job_publish_site,
        },
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        job_manager.start()
        try:
            yield
        finally:
            job_manager.stop()
            store.close()

    app = FastAPI(title="Rediscover Explorer", version="0.5.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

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
        hide_seen: bool = Query(False),
        stale_only: bool = Query(False),
    ) -> list[dict[str, Any]]:
        stale_map: dict[int, dict[str, Any]] = {}
        try:
            st = compute_batch_staleness(store, domain=active_domain, limit=500)
            for it in st.get("items") or []:
                stale_map[int(it["cluster_id"])] = it
        except Exception:
            pass
        rows = store.top_clusters(
            domain=active_domain,
            limit=limit if not stale_only else min(500, max(limit * 4, 250)),
            exclude_near_known=exclude_near_known,
            attestation_kind=attestation_kind or None,
            min_variants=min_variants,
            min_docs=min_docs,
            max_docs=max_docs,
            search=q or None,
            category=category or None,
            mysteries_only=mysteries_only,
            homographs_only=homographs_only,
            analyzed_only=analyzed_only or stale_only,
            source_type=source_type or None,
            discipline=discipline or None,
            dict_status=dict_status or None,
            hide_seen=hide_seen,
        )
        out = []
        for r in rows:
            s_info = stale_map.get(int(r["cluster_id"]))
            r["is_stale"] = bool(s_info)
            r["stale_reasons"] = s_info["reasons"] if s_info else []
            if stale_only and not s_info:
                continue
            out.append(r)
            if len(out) >= limit:
                break
        return out

    def _enrich_cluster_detail(detail: dict[str, Any]) -> dict[str, Any]:
        cid = int(detail["cluster_id"])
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
    @app.get("/api/activity")
    def api_activity(
        active_domain: str | None = Query(None, alias="domain"),
        event_type: str | None = Query(None),
        limit: int = Query(120, ge=1, le=400),
    ) -> dict[str, Any]:
        items = store.list_activity(domain=active_domain or None, event_type=event_type or None, limit=limit)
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
        return compute_batch_staleness(store, domain=active_domain or None, limit=limit)

    @app.get("/api/revisions")
    def api_revisions(
        active_domain: str | None = Query(None, alias="domain"),
        variant_key: str | None = Query(None),
        limit: int = Query(60, ge=1, le=200),
    ) -> dict[str, Any]:
        items = store.list_dossier_revisions(domain=active_domain or None, variant_key=variant_key or None, limit=limit)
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
        from rediscover.ocr.adapters.lemonade_vision import transcribe_page_lemonade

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

            page = transcribe_page_lemonade(
                image_path=img_path,
                page_num=1,
                router=router,
                model=chosen,
                language_hint=req.language_hint or "premodern Arabic or Judaeo-Arabic manuscript",
            )
            return {
                "model_used": page.model_used or chosen,
                "confidence": page.confidence,
                "damaged": page.damaged_flag,
                "damage_notes": page.damage_notes,
                "lines": [ln.text for ln in page.lines],
                "full_text": page.text,
                "translation": page.translation,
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
        if active_domain in {"greek_ancient", "latin_medieval"}:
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
            return classify_scan_with_vision(image_url=req.image_url, router=router, model=req.model or None)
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
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Evolution analysis failed: {exc}") from exc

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
        allowed = {"verified_recipe", "key_variant", "cross_craft_gem", "false_positive"}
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
