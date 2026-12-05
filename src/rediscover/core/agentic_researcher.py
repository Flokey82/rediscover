"""Agentic Auto-Researcher: bounded, tool-using philological research loop with:
  1. Corpus-Gap Planner (detects missing temporal/cultural/practice bridges & queries open catalogs:
     First1KGreek Byzantine medicine, Papyri.info DCLP medical papyri, QDL/BL cookbooks, Wellcome IIIF,
     untranscribed Cairo Genizah IIIF, Late Antique Latin receptaria, Syriac/Persian bridges)
  2. Hypothesis Verification & Falsification Memory (`research_hypotheses` SQLite table mirrored to
     CurationVault so nightly/interactive runs test & update open hypotheses instead of starting over)
  3. Multi-Stage Critique (Scientist + Skeptic Philologist: a dedicated adversarial second pass tries
     to debunk every lead for inflections, proper names, OCR errors, copyist slips, or botanical false
     friends before promoting any hypothesis!)
  4. Disk-Space & Fetch Safety Guards (monitors free GB, data/scans cache GB, and per-run fetch cap).
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rediscover.core.cross_lingual import get_cross_lingual_bridges_cached
from rediscover.core.llm.client import LLMRouter, extract_json_object
from rediscover.core.research_playbooks import (
    DEFAULT_EXTERNAL_SOURCE_CATALOG,
    build_agent_system_prompt,
    build_skeptic_system_prompt,
    get_research_playbook,
    list_external_source_catalog,
)
from rediscover.core.sifter import get_sifter_deck
from rediscover.core.store import RediscoverStore
from rediscover.core.synonyms import list_explicit_synonyms
from rediscover.core.witnesses import compare_witnesses
from rediscover.domains.syriac.corpus import SyriacEtymonIndex
from rediscover.ocr.iiif import fetch_iiif_folios, search_wellcome_manuscripts

# Backwards-compatible alias referencing the externalized, multi-discipline catalog
EXTERNAL_SOURCE_CATALOG: tuple[dict[str, Any], ...] = DEFAULT_EXTERNAL_SOURCE_CATALOG


def find_corpus_gaps(
    store: RediscoverStore,
    syriac_index: SyriacEtymonIndex | None = None,
    domain: str = "arabic_premodern",
    limit: int = 12,
) -> dict[str, Any]:
    """Deterministically detect missing temporal, cultural, and practice-vs-encyclopedia bridges."""
    gaps: list[dict[str, Any]] = []

    # 1. Missing Late Antique (4th-8th c.) or Latin bridge in live cross-lingual chains
    try:
        xb = get_cross_lingual_bridges_cached(store, syriac_index=syriac_index)
        for b in (xb.get("cognate_bridges") or [])[:50]:
            tl = b.get("timeline") or []
            cultures = {str(t.get("culture") or "") for t in tl}
            langs = {str(t.get("language") or "") for t in tl}
            has_greek = "Greek" in langs
            has_arabic = "Arabic" in langs or "Judaeo-Arabic" in langs
            has_syriac = "Syriac" in langs
            has_papyrus = "Greco-Egyptian Papyrus" in cultures
            has_latin = "Latin" in langs
            has_genizah = "Cairo Genizah (Judaeo-Arabic)" in cultures

            if has_greek and has_arabic and not has_syriac and not has_papyrus:
                gaps.append(
                    {
                        "gap_type": "late_antique_bridge",
                        "priority": 1,
                        "term": b["arabic"]["romanized"],
                        "canonical_form": b["arabic"]["canonical_form"],
                        "greek_form": b["greek"]["romanized"],
                        "meaning": b.get("known_meaning") or "",
                        "summary": f"Attested in Ancient Greek ({b['greek']['romanized']}) and Classical Arabic ({b['arabic']['romanized']}), but NO 4th–8th c. Byzantine, Syriac, or papyrus bridge witness is in our corpus yet.",
                        "recommended_catalogs": ["byzantine_cmg_oribasius_paul", "papyri_dclp_medical", "syriac_book_of_medicines"],
                    }
                )
            elif has_greek and has_arabic and not has_latin:
                gaps.append(
                    {
                        "gap_type": "latin_bridge",
                        "priority": 2,
                        "term": b["arabic"]["romanized"],
                        "canonical_form": b["arabic"]["canonical_form"],
                        "greek_form": b["greek"]["romanized"],
                        "meaning": b.get("known_meaning") or "",
                        "summary": f"Attested in Greek ({b['greek']['romanized']}) and Arabic ({b['arabic']['romanized']}), with no live Medieval Latin receptarium/herbal witness linked yet.",
                        "recommended_catalogs": ["cambridge_curious_cures_latin"],
                    }
                )
            elif has_arabic and not has_genizah and b["arabic"].get("doc_count", 0) >= 8:
                gaps.append(
                    {
                        "gap_type": "everyday_practice",
                        "priority": 3,
                        "term": b["arabic"]["romanized"],
                        "canonical_form": b["arabic"]["canonical_form"],
                        "greek_form": b["greek"]["romanized"],
                        "meaning": b.get("known_meaning") or "",
                        "summary": f"Frequent in formal encyclopedias ({b['arabic']['doc_count']} Arabic works) with zero everyday Cairo Genizah prescription attestations yet.",
                        "recommended_catalogs": ["papyri_dclp_medical", "qdl_bl_baghdadi_cookbook"],
                    }
                )
    except Exception:
        pass

    # 2. High-doc dictionary-unmatched candidates in Arabic lacking cookbook / Genizah / OCR witnesses
    if domain == "arabic_premodern":
        rows = store.conn.execute(
            """
            SELECT c.cluster_id, c.canonical_form, c.doc_count, c.total_occurrences, d.english_gloss,
                   (SELECT GROUP_CONCAT(DISTINCT doc.source_type)
                    FROM occurrences o JOIN documents doc ON doc.doc_id = o.doc_id
                    WHERE o.cluster_id = c.cluster_id) AS srcs
            FROM clusters c LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE c.domain = 'arabic_premodern' AND c.near_known_flag = 0
              AND c.dict_status IN ('unattested', 'unrecorded_variant')
              AND c.doc_count >= 5
            ORDER BY c.doc_count DESC
            LIMIT 12
            """
        ).fetchall()
        for r in rows:
            srcs = set((r["srcs"] or "").split(","))
            if "genizah_pgp" not in srcs and "ocr" not in srcs:
                rom = store._romanize_for_domain("arabic_premodern", r["canonical_form"])
                gaps.append(
                    {
                        "gap_type": "unattested_loanword",
                        "priority": 2,
                        "cluster_id": int(r["cluster_id"]),
                        "term": rom,
                        "canonical_form": r["canonical_form"],
                        "meaning": r["english_gloss"] or "",
                        "summary": f"Dictionary-unmatched term '{rom}' appears in {r['doc_count']} formal books ({', '.join(sorted(srcs))}) but lacks Persian/Syriac/Genizah or unedited manuscript corroboration.",
                        "recommended_catalogs": ["persian_kitab_al_abniya", "maimonides_drug_glossary", "qdl_bl_ibn_razin_fadalat"],
                    }
                )

    gaps.sort(key=lambda g: (g.get("priority", 9), g.get("term", "")))
    return {
        "domain": domain,
        "gap_count": len(gaps),
        "gaps": gaps[:limit],
        "catalog_summary": [
            {"id": c["id"], "title": c["title"], "era_ce": c["era_ce"], "gap_types": c["gap_types"]}
            for c in EXTERNAL_SOURCE_CATALOG
        ],
    }


AGENT_SYSTEM_PROMPT = build_agent_system_prompt("mystery_lexicon", "general_research")

SKEPTIC_SYSTEM_PROMPT = build_skeptic_system_prompt("mystery_lexicon", "general_research")


def run_skeptic_critique(
    router: LLMRouter,
    model: str,
    goal: str,
    scientist_report: dict[str, Any],
    trace: list[dict[str, Any]],
    playbook: str = "mystery_lexicon",
    lens: str = "general_research",
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Run the adversarial Skeptic pass over a Scientist draft + FULL raw tool observations."""
    skeptic_prompt = build_skeptic_system_prompt(playbook, lens, data_root=data_root)
    compact_trace = [
        {
            "step": t.get("step"),
            "tool": t.get("tool"),
            "args": t.get("args"),
            "observation": (t.get("_full_observation") or t.get("observation_preview") or "")[:3200],
        }
        for t in trace
        if t.get("tool") and t.get("tool") != "finish_report"
    ]
    user_payload = json.dumps(
        {
            "goal": goal,
            "playbook": playbook,
            "lens": lens,
            "tool_notes": (
                "Note: `find_corpus_gaps`, `inspect_cluster`, `search_procedures`, and `semantic_search` read the ingested primary database; "
                "`search_untranscribed_pgp` searches ONLY English metadata of untranscribed Genizah fragments (0 hits there does NOT contradict OpenITI!)."
            ),
            "scientist_draft": scientist_report,
            "raw_tool_observations": compact_trace[:12],
        },
        ensure_ascii=False,
    )
    try:
        parsed, _used = router.chat_json(
            system_prompt=skeptic_prompt,
            user_prompt=(
                "Audit this Scientist draft strictly against the raw tool observations and return ONLY the JSON critique:\n"
                + user_payload[:18000]
            ),
            provider="lemonade",
            model=model,
            role="agent",
            temperature=0.10,
            max_tokens=1600,
            disable_thinking=True,
        )
        ov = str(parsed.get("overall_verdict") or "downgraded").strip().lower()
        if ov not in {"survived", "downgraded", "debunked"}:
            ov = "downgraded"
        rec_st = str(parsed.get("recommended_hypothesis_status") or "").strip().lower()
        if rec_st not in {"supported", "open", "needs_expert", "refuted"}:
            rec_st = "supported" if ov == "survived" else ("refuted" if ov == "debunked" else "needs_expert")
        # Enforce hard safety rule: a debunked lead can NEVER be promoted to 'supported'
        if ov == "debunked" and rec_st == "supported":
            rec_st = "refuted"
        elif ov == "downgraded" and rec_st == "supported":
            rec_st = "needs_expert"
        return {
            "overall_verdict": ov,
            "recommended_hypothesis_status": rec_st,
            "summary": str(parsed.get("summary") or "").strip(),
            "challenges": parsed.get("challenges") if isinstance(parsed.get("challenges"), list) else [],
            "surviving_leads": parsed.get("surviving_leads") if isinstance(parsed.get("surviving_leads"), list) else [],
            "debunked_claims": parsed.get("debunked_claims") if isinstance(parsed.get("debunked_claims"), list) else [],
            "model_used": model,
        }
    except Exception as exc:
        return {
            "overall_verdict": "unreviewed",
            "recommended_hypothesis_status": "needs_expert",
            "summary": f"Skeptic pass could not complete ({exc}); defaulting hypothesis to needs_expert.",
            "challenges": [],
            "surviving_leads": [],
            "debunked_claims": [],
            "model_used": model,
        }


class AgenticResearcher:
    """Bounded, reproducible tool-using research agent over Rediscover's store & open IIIF archives."""

    def __init__(
        self,
        store: RediscoverStore,
        router: LLMRouter,
        data_root: Path,
        syriac_index: SyriacEtymonIndex | None = None,
        allow_fetch: bool = False,
        model: str | None = None,
        min_free_gb: float = 20.0,
        max_scan_cache_gb: float = 10.0,
        max_fetches_per_run: int = 3,
        enable_skeptic: bool = True,
        auto_save_hypothesis: bool = True,
    ) -> None:
        self.store = store
        self.router = router
        self.data_root = data_root
        self.syriac_index = syriac_index
        self.allow_fetch = allow_fetch
        self.model = model
        self.min_free_gb = max(1.0, float(min_free_gb))
        self.max_scan_cache_gb = max(0.5, float(max_scan_cache_gb))
        self.max_fetches_per_run = max(0, int(max_fetches_per_run))
        self.enable_skeptic = enable_skeptic
        self.auto_save_hypothesis = auto_save_hypothesis
        self._fetches_this_run = 0
        self._current_run_id = ""
        self._current_model = ""
        self._current_domain = "arabic_premodern"
        self._recorded_hyp_id: str | None = None

    def check_disk_budget(self) -> dict[str, Any]:
        """Inspect available disk space and local scans/ cache size before pulling any new data."""
        target = self.data_root if self.data_root.exists() else Path(".")
        du = shutil.disk_usage(target)
        free_gb = round(du.free / (1024**3), 2)
        total_gb = round(du.total / (1024**3), 2)
        scans_dir = self.data_root / "scans"
        scans_bytes = (
            sum(p.stat().st_size for p in scans_dir.rglob("*") if p.is_file())
            if scans_dir.exists()
            else 0
        )
        scans_gb = round(scans_bytes / (1024**3), 3)
        ok = (
            free_gb >= self.min_free_gb
            and scans_gb < self.max_scan_cache_gb
            and self._fetches_this_run < self.max_fetches_per_run
        )
        reason = ""
        if free_gb < self.min_free_gb:
            reason = f"Low disk space: {free_gb:.2f} GB free < minimum safety floor {self.min_free_gb:.1f} GB"
        elif scans_gb >= self.max_scan_cache_gb:
            reason = f"Scan cache limit reached: data/scans uses {scans_gb:.2f} GB >= cap {self.max_scan_cache_gb:.1f} GB"
        elif self._fetches_this_run >= self.max_fetches_per_run:
            reason = f"Per-run fetch budget reached ({self._fetches_this_run}/{self.max_fetches_per_run})"
        return {
            "ok": ok,
            "free_gb": free_gb,
            "total_gb": total_gb,
            "min_free_gb": self.min_free_gb,
            "scans_cache_gb": scans_gb,
            "max_scan_cache_gb": self.max_scan_cache_gb,
            "fetches_used": self._fetches_this_run,
            "max_fetches_per_run": self.max_fetches_per_run,
            "reason": reason,
        }

    def _exec_tool(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "list_top_mysteries":
            dom = str(args.get("domain") or self._current_domain)
            ds = str(args.get("dict_status") or "unattested")
            lim = min(20, max(1, int(args.get("limit", 10))))
            rows = self.store.top_clusters(
                domain=dom,
                limit=lim,
                exclude_near_known=True,
                min_docs=2,
                dict_status=ds,
            )
            return {
                "domain": dom,
                "dict_status": ds,
                "count": len(rows),
                "clusters": [
                    {
                        "cluster_id": r["cluster_id"],
                        "canonical_form": r["canonical_form"],
                        "romanized": r["romanized"],
                        "variant_key": r["variant_key"],
                        "doc_count": r["doc_count"],
                        "total_occurrences": r["total_occurrences"],
                        "variants": list((r.get("variant_forms") or {}).keys())[:5],
                        "attestation_kind": r["attestation_kind"],
                        "english_gloss": r.get("english_gloss") or "",
                    }
                    for r in rows
                ],
            }

        if tool == "inspect_cluster":
            cid = int(args.get("cluster_id", 0))
            det = self.store.cluster_detail(cid)
            if not det:
                return {"error": f"Cluster {cid} not found"}
            syr = (
                self.syriac_index.lookup_arabic_cognates([det["canonical_form"]], max_results=3)
                if self.syriac_index and det.get("domain") == "arabic_premodern"
                else []
            )
            syns = list_explicit_synonyms(self.store, cluster_id=cid, limit=8)
            return {
                "cluster_id": cid,
                "domain": det["domain"],
                "canonical_form": det["canonical_form"],
                "romanized": det["romanized"],
                "variant_key": det["variant_key"],
                "variant_forms": dict(list((det.get("variant_forms") or {}).items())[:8]),
                "doc_count": det["doc_count"],
                "dict_status": det.get("dict_status"),
                "dict_meta": det.get("dict_meta"),
                "existing_dossier": {
                    "english_gloss": det.get("english_gloss") or "",
                    "category": det.get("category") or "",
                    "summary": (det.get("summary") or "")[:300],
                },
                "syriac_cognates": [{"syriac": h["syriac"], "romanized": h["romanized"]} for h in syr],
                "explicit_synonyms": [
                    {"language": s["language"], "foreign": s["foreign_form"], "doc_id": s["doc_id"], "context": s["context"][:140]}
                    for s in syns
                ],
                "sample_passages": [
                    {
                        "doc_id": o["doc_id"],
                        "date_ah": o.get("date_ah"),
                        "region": o.get("region"),
                        "surface_form": o["surface_form"],
                        "snippet": f"{o['context_before'][-80:]} 【{o['surface_form']}】 {o['context_after'][:80]}",
                    }
                    for o in (det.get("occurrences") or [])[:6]
                ],
            }

        if tool == "guild_neighbors":
            cid = int(args.get("cluster_id", 0))
            lim = min(20, max(1, int(args.get("limit", 12))))
            det = self.store.cluster_detail(cid)
            if not det:
                return {"error": f"Cluster {cid} not found"}
            return {
                "cluster_id": cid,
                "canonical_form": det["canonical_form"],
                "romanized": det.get("romanized") or "",
                "neighbors": [
                    {
                        "cluster_id": n.get("cluster_id"),
                        "canonical_form": n.get("canonical_form"),
                        "romanized": n.get("romanized"),
                        "english_gloss": n.get("english_gloss") or "",
                        "pmi": n.get("pmi"),
                        "co_docs": n.get("co_docs"),
                    }
                    for n in (det.get("guild_neighbors") or [])[:lim]
                ],
            }

        if tool == "semantic_search":
            q = str(args.get("query") or "").strip()
            dom = str(args.get("domain") or self._current_domain)
            lim = min(12, max(1, int(args.get("limit", 8))))
            if not q:
                return {"error": "query is required"}
            try:
                from rediscover.core.semantic_search import semantic_search_passages

                res = semantic_search_passages(
                    store=self.store,
                    router=self.router,
                    query=q,
                    domain=dom,
                    limit=lim,
                    use_reranker=False,
                )
                return {
                    "query": q,
                    "domain": dom,
                    "expanded_terms": res.get("expanded_terms") or [],
                    "hits": [
                        {
                            "doc_id": h.get("doc_id"),
                            "title": h.get("title") or "",
                            "seq_idx": h.get("seq_idx"),
                            "date_ce": h.get("date_ce"),
                            "snippet": str(h.get("snippet") or h.get("raw_text") or "")[:240],
                        }
                        for h in (res.get("results") or [])[:lim]
                    ],
                }
            except Exception:
                hits = self.store.search_passages(q, domain=dom, limit=lim)
                return {
                    "query": q,
                    "domain": dom,
                    "fallback": "fts5",
                    "hits": [
                        {
                            "doc_id": h["doc_id"],
                            "title": h.get("title", ""),
                            "seq_idx": h.get("seq_idx"),
                            "snippet": str(h.get("snippet") or h.get("raw_text") or "")[:240],
                        }
                        for h in hits[:lim]
                    ],
                }

        if tool == "search_procedures":
            dom = str(args.get("domain") or self._current_domain)
            cat = str(args.get("category") or "").strip() or None
            q = str(args.get("query") or "").strip()
            lim = min(15, max(1, int(args.get("limit", 10))))
            extracted = self.store.list_extracted_procedures(domain=dom, category=cat, q=q, limit=lim)
            from rediscover.core.procedures import build_procedure_index

            idx = build_procedure_index(self.store, domain=dom)
            q_low = q.lower()
            matched_fams = []
            for f in idx.get("families") or []:
                if cat and f.get("category") != cat:
                    continue
                if q_low and q_low not in f"{f.get('label', '')} {' '.join(f.get('core_materials') or [])}".lower():
                    continue
                matched_fams.append(
                    {
                        "family_id": f["family_id"],
                        "label": f["label"],
                        "category": f["category"],
                        "variant_count": f["variant_count"],
                        "manuscript_count": f["manuscript_count"],
                        "core_materials": (f.get("core_materials") or [])[:6],
                        "earliest_year": f.get("earliest_year"),
                        "latest_year": f.get("latest_year"),
                    }
                )
                if len(matched_fams) >= lim:
                    break
            return {
                "domain": dom,
                "category": cat,
                "query": q,
                "saved_llm_protocols": [
                    {
                        "doc_id": it["doc_id"],
                        "seq_idx": it["seq_idx"],
                        "title": it["title"],
                        "category": it["category"],
                        "preparation_type": it["preparation_type"],
                        "confidence": it["confidence"],
                    }
                    for it in (extracted.get("items") or [])[:lim]
                ],
                "variant_families": matched_fams,
            }

        if tool == "extract_protocol":
            from rediscover.core.procedures import extract_structured_procedures

            dom = str(args.get("domain") or self._current_domain)
            lens = str(args.get("lens") or getattr(self, "_current_lens", "general_research"))
            did = str(args.get("doc_id") or "").strip()
            sq = int(args.get("seq_idx", 0))
            txt = str(args.get("text") or "").strip()
            pid = args.get("passage_id")
            dtitle = ""
            if not txt and pid is not None:
                prow = self.store.conn.execute(
                    "SELECT p.raw_text, p.doc_id, p.seq_idx, d.title AS doc_title FROM passages p LEFT JOIN documents d ON d.doc_id = p.doc_id WHERE p.passage_id = ?",
                    (int(pid),),
                ).fetchone()
                if prow:
                    txt = str(prow["raw_text"] or "")
                    did = did or str(prow["doc_id"] or "")
                    dtitle = str(prow["doc_title"] or did)
                    sq = int(prow["seq_idx"])
            elif not txt and did:
                prow = self.store.conn.execute(
                    "SELECT p.passage_id, p.raw_text, d.title AS doc_title FROM passages p LEFT JOIN documents d ON d.doc_id = p.doc_id WHERE p.doc_id = ? AND p.seq_idx = ?",
                    (did, sq),
                ).fetchone()
                if prow:
                    txt = str(prow["raw_text"] or "")
                    pid = int(prow["passage_id"])
                    dtitle = str(prow["doc_title"] or did)
            if not txt:
                return {"error": "Provide doc_id+seq_idx, passage_id, or text to extract_protocol."}
            return extract_structured_procedures(
                router=self.router,
                text=txt,
                domain=dom,
                doc_id=did,
                doc_title=dtitle,
                seq_idx=sq,
                passage_id=int(pid) if pid is not None else None,
                model=self._current_model or None,
                store=self.store,
                persist=False,
                lens=lens,
            )

        if tool == "query_social_graph":
            q = str(args.get("query") or "").strip()
            kind = str(args.get("kind") or "actors").strip().lower()
            lim = min(15, max(1, int(args.get("limit", 10))))
            social_db = self.data_root / "social.db"
            if not social_db.exists():
                return {"available": False, "note": "data/social.db not initialized yet."}
            from rediscover.social.store import SocialStore

            sstore = SocialStore(social_db)
            try:
                if kind == "letters":
                    rows = sstore.list_letters(q=q or None, limit=lim)
                    return {
                        "kind": "letters",
                        "count": len(rows),
                        "items": [
                            {
                                "letter_id": r.get("letter_id"),
                                "title": r.get("title"),
                                "corpus": r.get("corpus"),
                                "date_ce": r.get("date_ce"),
                                "summary": str(r.get("english_summary") or "")[:180],
                            }
                            for r in rows[:lim]
                        ],
                    }
                if kind == "opinions":
                    rows = sstore.list_opinions(limit=lim)
                    if q:
                        ql = q.lower()
                        rows = [r for r in rows if ql in json.dumps(r, ensure_ascii=False).lower()]
                    return {"kind": "opinions", "count": len(rows), "items": rows[:lim]}
                # Default: actors
                rows = sstore.list_actors(q=q or None, limit=lim)
                return {
                    "kind": "actors",
                    "count": len(rows),
                    "items": [
                        {
                            "actor_id": r.get("actor_id"),
                            "name": r.get("canonical_name"),
                            "role": r.get("patronymic_or_role"),
                            "letter_count": r.get("letter_count"),
                            "avg_polarity": r.get("avg_polarity"),
                        }
                        for r in rows[:lim]
                    ],
                }
            finally:
                sstore.close()

        if tool == "compare_witnesses":
            cid = int(args.get("cluster_id", 0))
            w = compare_witnesses(self.store, cid, max_witnesses=4, window_tokens=10)
            return {
                "cluster_id": cid,
                "witness_count": w.get("witness_count", 0),
                "witnesses": [
                    {
                        "doc_id": item["doc_id"],
                        "year_label": item.get("year_label"),
                        "surface_form": item.get("surface_form"),
                        "diff_ratio": item.get("diff_ratio"),
                    }
                    for item in (w.get("witnesses") or [])[:4]
                ],
            }

        if tool == "search_corpus":
            q = str(args.get("query") or "").strip()
            dom = str(args.get("domain") or self._current_domain)
            lim = min(10, max(1, int(args.get("limit", 6))))
            if not q:
                return {"error": "query is required"}
            # Guard against Latin transliteration searched in Arabic/Greek FTS5 index
            if dom == "arabic_premodern" and not re.search(r"[\u0600-\u06FF\u0590-\u05FF]", q):
                return {
                    "query": q,
                    "domain": dom,
                    "hits": [],
                    "hint": "Query contains no Arabic/Hebrew script. Pass Arabic script (e.g. 'قلقند') or call inspect_cluster(cluster_id=...) directly!",
                }
            hits = self.store.search_passages(q, domain=dom, limit=lim)
            # If multi-word exact phrase missed, split and search each individual word!
            if not hits and len(q.split()) > 1:
                seen_pids: set[int] = set()
                per_w = max(2, lim // len(q.split()))
                for word in q.split()[:4]:
                    for h in self.store.search_passages(word, domain=dom, limit=per_w):
                        pid = int(h["passage_id"])
                        if pid not in seen_pids:
                            seen_pids.add(pid)
                            hits.append(h)
            return {
                "query": q,
                "domain": dom,
                "hit_count": len(hits),
                "hits": [
                    {
                        "doc_id": h["doc_id"],
                        "title": h.get("title", ""),
                        "date_ah": h.get("date_ah"),
                        "snippet": str(h.get("snippet") or h.get("raw_text") or "")[:240],
                    }
                    for h in hits[:lim]
                ],
            }

        if tool == "search_explicit_synonyms":
            dom = args.get("domain") or self._current_domain
            lang = args.get("language") or None
            lim = min(20, max(1, int(args.get("limit", 12))))
            items = list_explicit_synonyms(self.store, domain=dom, language=lang, limit=lim)
            return {
                "count": len(items),
                "items": [
                    {
                        "doc_id": it["doc_id"],
                        "heading": it.get("passage_heading") or "",
                        "anchor": it.get("anchor_canonical") or it.get("anchor_form") or "",
                        "language": it["language"],
                        "foreign": it["foreign_form"],
                        "context": it["context"][:140],
                    }
                    for it in items
                ],
            }

        if tool == "find_corpus_gaps":
            dom = str(args.get("domain") or self._current_domain)
            lim = min(20, max(1, int(args.get("limit", 10))))
            return find_corpus_gaps(self.store, syriac_index=self.syriac_index, domain=dom, limit=lim)

        if tool == "query_external_catalogs":
            gtype = str(args.get("gap_type") or "").strip().lower()
            q = str(args.get("query") or "").strip().lower()
            catalog = list_external_source_catalog(self.data_root)
            matched = []
            for entry in catalog:
                blob = f"{entry['id']} {entry['title']} {entry['source']} {entry['why_it_fills_gap']} {' '.join(entry.get('gap_types') or [])} {' '.join(entry.get('disciplines') or [])}".lower()
                if gtype and gtype not in (entry.get("gap_types") or []) and gtype not in blob:
                    continue
                if q and q not in blob:
                    continue
                matched.append(dict(entry))
            if not matched:
                matched = [dict(c) for c in catalog[:6]]
            return {"gap_type": gtype, "query": q, "matches": matched}

        if tool == "list_hypotheses":
            dom = args.get("domain") or None
            st = args.get("status") or None
            lim = min(30, max(1, int(args.get("limit", 15))))
            items = self.store.list_hypotheses(domain=dom, status=st, limit=lim)
            return {
                "stats": self.store.hypothesis_stats(domain=dom),
                "hypotheses": [
                    {
                        "hyp_id": h["hyp_id"],
                        "domain": h["domain"],
                        "title": h["title"],
                        "romanized": h["romanized"],
                        "status": h["status"],
                        "skeptic_verdict": h["skeptic_verdict"],
                        "claim": h["claim"][:220],
                        "updated_at": h["updated_at"],
                    }
                    for h in items
                ],
            }

        if tool == "record_hypothesis":
            hid = str(args.get("hyp_id") or "").strip()
            if not hid:
                slug = re.sub(r"[^a-z0-9]+", "_", str(args.get("romanized") or args.get("title") or "lead").lower()).strip("_")[:28]
                hid = f"hyp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{slug}"
            # Agent cannot self-promote directly to 'supported' if skeptic is enabled -> save as 'open' until skeptic runs
            req_status = str(args.get("status") or "open").strip().lower()
            if self.enable_skeptic and req_status == "supported":
                req_status = "open"
            saved = self.store.upsert_hypothesis(
                hyp_id=hid,
                domain=str(args.get("domain") or self._current_domain),
                variant_key=str(args.get("variant_key") or ""),
                canonical_form=str(args.get("canonical_form") or ""),
                romanized=str(args.get("romanized") or ""),
                title=str(args.get("title") or "Untitled Hypothesis")[:160],
                claim=str(args.get("claim") or "")[:1000],
                status=req_status,
                evidence=args.get("evidence") if isinstance(args.get("evidence"), list) else [],
                sources=args.get("sources") if isinstance(args.get("sources"), list) else [],
                model_used=self._current_model,
                run_id=self._current_run_id,
            )
            self._recorded_hyp_id = saved["hyp_id"]
            return {"saved": True, "hyp_id": saved["hyp_id"], "status": saved["status"]}

        if tool == "search_wellcome_iiif":
            q = str(args.get("query") or "medicine pharmacology").strip()
            lang = str(args.get("language") or "ara").strip()
            lim = min(10, max(1, int(args.get("limit", 6))))
            hits = search_wellcome_manuscripts(query=q, language=lang, limit=lim)
            return {"query": q, "language": lang, "hits": hits}

        if tool == "search_untranscribed_pgp":
            deck = str(args.get("deck") or "medical_untrans").strip()
            q = str(args.get("search") or "").strip()
            lim = min(10, max(1, int(args.get("limit", 6))))
            res = get_sifter_deck(self.store, self.data_root, deck=deck, search=q, limit=lim)
            return {
                "deck": deck,
                "deck_total": res.get("deck_total", 0),
                "items": [
                    {
                        "scan_id": it["scan_id"],
                        "shelfmark": it["shelfmark"],
                        "languages": it["languages"],
                        "orig_type": it["orig_type"],
                        "description": (it.get("description") or "")[:180],
                        "manifest_url": it["manifest_url"],
                    }
                    for it in (res.get("items") or [])
                ],
            }

        if tool == "fetch_and_ocr_iiif":
            if not self.allow_fetch:
                return {
                    "blocked": True,
                    "reason": "Live IIIF download/OCR is disabled in safe mode (pass allow_fetch=True / --allow-fetch to enable). Record this manifest_url in recommended_sources_to_pull instead.",
                }
            budget = self.check_disk_budget()
            if not budget["ok"]:
                return {
                    "blocked": True,
                    "disk_guard": budget,
                    "reason": f"Disk/fetch safety guard blocked download: {budget['reason']}. Record this manifest_url in recommended_sources_to_pull instead.",
                }
            manifest_url = str(args.get("manifest_url") or "").strip()
            if not manifest_url:
                return {"error": "manifest_url is required"}
            self._fetches_this_run += 1
            doc_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.get("doc_id") or "agent_iiif"))[:60]
            max_pages = min(2, max(1, int(args.get("max_pages", 1))))
            script = str(args.get("script") or "arabic").strip().lower()
            out_dir = self.data_root / "scans" / f"agent_{doc_id}"
            info = fetch_iiif_folios(manifest_url=manifest_url, out_dir=out_dir, start_page=1, max_pages=max_pages, width=2600)
            from rediscover.ocr.adapters.kraken_wsl import resolve_kraken_model
            from rediscover.ocr.router import HybridOcrRouter

            kinfo = resolve_kraken_model(script_guess=script, title=doc_id)
            ocr_rt = HybridOcrRouter(
                local_engine="kraken_wsl",
                kraken_model=kinfo["path"],
                allow_gemini_escalation=False,
                preprocess_mode="auto",
                script_hint=script,
            )
            ocr_doc = ocr_rt.process_folder(
                images_dir=out_dir,
                doc_id=doc_id,
                title=info.get("title") or doc_id,
                output_json=self.data_root / "ocr" / f"{doc_id}.ocr.json",
            )
            return {
                "doc_id": doc_id,
                "title": info.get("title") or doc_id,
                "pages_ocr": len(ocr_doc.pages),
                "preview": [
                    {"page": p.page_num, "confidence": p.confidence, "notes": p.damage_notes, "text": p.text[:400]}
                    for p in ocr_doc.pages
                ],
            }

        return {"error": f"Unknown tool: {tool}"}

    def run(
        self,
        goal: str,
        domain: str = "arabic_premodern",
        max_steps: int = 8,
        reports_dir: Path | None = None,
        on_progress: Callable[[float, str], None] | None = None,
        playbook: str = "mystery_lexicon",
        lens: str = "general_research",
        custom_instructions: str = "",
    ) -> dict[str, Any]:
        """Run a bounded Observe -> Hypothesize -> Tool-Act -> Skeptic Critique -> Report loop."""
        run_id = f"agent_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        chosen_model = self.router.pick_best_model(role="agent", requested=self.model)
        pb_cfg = get_research_playbook(playbook, data_root=self.data_root)
        active_lens = (lens or pb_cfg.get("default_lens") or "general_research").strip()
        effective_goal = (goal or pb_cfg.get("default_goal") or "").strip()

        self._current_run_id = run_id
        self._current_model = chosen_model
        self._current_domain = domain
        self._current_lens = active_lens
        self._current_playbook = pb_cfg["id"]
        self._recorded_hyp_id = None

        disk_info = self.check_disk_budget()
        hyp_stats = self.store.hypothesis_stats(domain=domain)
        open_hyps = self.store.list_hypotheses(domain=domain, status="open", limit=5)
        open_hyps_note = (
            "\nExisting OPEN hypotheses in memory (consider testing/updating if relevant): "
            + "; ".join(f"{h['hyp_id']}: {h['title']}" for h in open_hyps)
            if open_hyps
            else "\nHypothesis memory currently has 0 open hypotheses."
        )

        system_prompt = build_agent_system_prompt(
            playbook_id=pb_cfg["id"],
            lens_id=active_lens,
            custom_instructions=custom_instructions,
            data_root=self.data_root,
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Research Goal: {effective_goal}\n"
                    f"Primary Domain: {domain} | Lens: {active_lens} | Playbook: {pb_cfg['id']}\n"
                    f"Max Steps: {max_steps} (you MUST call `finish_report` by step {max_steps}).\n"
                    f"Live IIIF fetch/OCR enabled: {self.allow_fetch} "
                    f"(disk free: {disk_info['free_gb']} GB, floor: {disk_info['min_free_gb']} GB, "
                    f"scan cache: {disk_info['scans_cache_gb']}/{disk_info['max_scan_cache_gb']} GB, "
                    f"fetch budget: {disk_info['max_fetches_per_run']})."
                    f"{open_hyps_note}\n"
                    f"Hypothesis totals: {hyp_stats}.\n"
                    "Begin by inspecting the database, procedures, corpus gaps, social graph, or hypotheses according to your playbook."
                ),
            },
        ]

        trace: list[dict[str, Any]] = []
        final_report: dict[str, Any] | None = None
        total_phases = max_steps + (1 if self.enable_skeptic else 0)

        for step in range(1, max_steps + 1):
            if on_progress:
                on_progress((step - 1) / total_phases, f"Scientist step {step}/{max_steps}: reasoning...")
            if step == max_steps:
                messages.append(
                    {
                        "role": "user",
                        "content": "This is your FINAL step. Call `finish_report` now synthesizing all primary evidence gathered.",
                    }
                )
            raw_content, _used = self.router.chat_messages(
                messages=messages,
                provider="lemonade",
                model=chosen_model,
                role="agent",
                temperature=0.15,
                max_tokens=1800,
                json_mode=False,
                disable_thinking=True,
            )
            try:
                action = extract_json_object(raw_content)
            except Exception as exc:
                trace.append({"step": step, "error": f"JSON parse error: {exc}", "raw": raw_content[:400]})
                messages.append({"role": "assistant", "content": raw_content[:600]})
                messages.append({"role": "user", "content": "Return ONLY a valid JSON object with keys thought, tool, args."})
                continue

            thought = str(action.get("thought") or "").strip()
            tool = str(action.get("tool") or "").strip()
            args = action.get("args") if isinstance(action.get("args"), dict) else {}

            # Graceful recovery when a model outputs the final report JSON directly without wrapping in tool='finish_report'
            if not tool and ("executive_summary" in action or "primary_evidence" in action):
                tool = "finish_report"
                args = action

            if tool == "finish_report":
                final_report = args
                trace.append({"step": step, "thought": thought, "tool": tool, "status": "completed"})
                break

            if on_progress:
                on_progress((step - 0.5) / total_phases, f"Scientist step {step}/{max_steps}: {tool}({json.dumps(args, ensure_ascii=False)[:70]})")
            try:
                obs = self._exec_tool(tool, args)
            except Exception as exc:
                obs = {"error": str(exc)}

            obs_str = json.dumps(obs, ensure_ascii=False)
            if len(obs_str) > 4500:
                obs_str = obs_str[:4500] + "... [truncated]"

            trace.append(
                {
                    "step": step,
                    "thought": thought,
                    "tool": tool,
                    "args": args,
                    "observation_preview": obs_str[:1200],
                    "_full_observation": obs_str,
                }
            )
            messages.append({"role": "assistant", "content": json.dumps({"thought": thought, "tool": tool, "args": args}, ensure_ascii=False)})
            messages.append({"role": "user", "content": f"Tool `{tool}` observation:\n{obs_str}"})

        if final_report is None:
            final_report = {
                "title": f"Partial Agentic Investigation: {goal[:80]}",
                "verdict": "open_investigation",
                "executive_summary": "Agent reached step budget before calling finish_report; inspect tool trace below.",
                "primary_evidence": [],
                "working_hypotheses": [],
                "recommended_sources_to_pull": [],
                "open_questions_for_domain_expert": [],
            }

        # Multi-Stage Critique: Adversarial Skeptic pass (domain & playbook aware)!
        skeptic_review: dict[str, Any] | None = None
        if self.enable_skeptic:
            if on_progress:
                on_progress((total_phases - 0.5) / total_phases, "Running Skeptic critique pass to stress-test claims...")
            skeptic_review = run_skeptic_critique(
                router=self.router,
                model=chosen_model,
                goal=effective_goal,
                scientist_report=final_report,
                trace=trace,
                playbook=pb_cfg["id"],
                lens=active_lens,
                data_root=self.data_root,
            )

        # Persist lead into Hypothesis Memory (status gated by Skeptic verdict!)
        saved_hyp: dict[str, Any] | None = None
        if self.auto_save_hypothesis:
            pterm = final_report.get("primary_term") if isinstance(final_report.get("primary_term"), dict) else {}
            hyp_status = "open"
            sk_verdict = "unreviewed"
            sk_notes = ""
            if skeptic_review:
                sk_verdict = str(skeptic_review.get("overall_verdict") or "unreviewed")
                hyp_status = str(skeptic_review.get("recommended_hypothesis_status") or "needs_expert")
                sk_notes = str(skeptic_review.get("summary") or "")
            elif final_report.get("verdict") == "false_positive_ruled_out":
                hyp_status = "refuted"
            # Update the hypothesis recorded during this run (avoiding duplicate rows!) or create one
            target_hyp_id = self._recorded_hyp_id or f"hyp_{run_id}"
            saved_hyp = self.store.upsert_hypothesis(
                hyp_id=target_hyp_id,
                domain=domain,
                variant_key=str(pterm.get("variant_key") or ""),
                canonical_form=str(pterm.get("canonical_form") or ""),
                romanized=str(pterm.get("romanized") or ""),
                title=str(final_report.get("title") or goal[:120]),
                claim=str(final_report.get("executive_summary") or ""),
                status=hyp_status,
                skeptic_verdict=sk_verdict,
                skeptic_notes=sk_notes,
                evidence=final_report.get("primary_evidence") if isinstance(final_report.get("primary_evidence"), list) else [],
                sources=final_report.get("recommended_sources_to_pull") if isinstance(final_report.get("recommended_sources_to_pull"), list) else [],
                human_verified=False,
                model_used=chosen_model,
                run_id=run_id,
            )

        clean_trace = [{k: v for k, v in t.items() if k != "_full_observation"} for t in trace]
        result: dict[str, Any] = {
            "plan_id": run_id,
            "run_id": run_id,
            "kind": "agentic",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "domain": domain,
            "lens": active_lens,
            "playbook": pb_cfg["id"],
            "goal": effective_goal,
            "model_used": chosen_model,
            "allow_fetch": self.allow_fetch,
            "disk_budget_after": self.check_disk_budget(),
            "human_verified": False,
            "steps_taken": len(clean_trace),
            "report": final_report,
            "skeptic_review": skeptic_review,
            "hypothesis": saved_hyp,
            "trace": clean_trace,
            "summary": (
                f"Agentic report {run_id}: {final_report.get('title', 'Done')} "
                + (f"[Skeptic: {skeptic_review['overall_verdict']} → {saved_hyp['status'] if saved_hyp else ''}]" if skeptic_review else "")
            ).strip(),
        }

        if reports_dir is not None:
            reports_dir.mkdir(parents=True, exist_ok=True)
            jp = reports_dir / f"{run_id}.json"
            mp = reports_dir / f"{run_id}.md"
            result["markdown_path"] = str(mp)
            result["json_path"] = str(jp)
            result["md_path"] = str(mp)
            jp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            md = _render_agent_report_md(result)
            mp.write_text(md, encoding="utf-8")

        if on_progress:
            on_progress(1.0, result["summary"])
        return result


def _render_agent_report_md(res: dict[str, Any]) -> str:
    rep = res.get("report") or {}
    sk = res.get("skeptic_review")
    hyp = res.get("hypothesis")
    lines = [
        f"# Agentic Research Lab Report — `{res['run_id']}`",
        "",
        f"- **Generated (UTC):** {res['generated_at']}",
        f"- **Domain:** `{res['domain']}` | **Model:** `{res['model_used']}` | **Steps:** {res['steps_taken']}",
        f"- **Epistemic Status:** `human_verified: false` (Scientist + Skeptic AI investigation; primary evidence listed separately)",
        f"- **Scientist Verdict:** `{rep.get('verdict', 'open')}`"
        + (f" | **Skeptic Verdict:** `{sk.get('overall_verdict')}` → Hypothesis `{hyp.get('status') if hyp else ''}`" if sk else ""),
        "",
        f"> **Goal:** {res['goal']}",
        "",
        f"## {rep.get('title') or 'Investigation Summary'}",
        "",
        str(rep.get("executive_summary") or ""),
        "",
        "### A. Primary Witness Evidence (Observed Directly From Corpora)",
    ]
    for b in rep.get("primary_evidence") or ["(None recorded)"]:
        lines.append(f"- {b}")
    lines.extend(["", "### B. Scientist Working Hypotheses (`human_verified: false`)"])
    for b in rep.get("working_hypotheses") or ["(None recorded)"]:
        lines.append(f"- {b}")

    if sk:
        lines.extend(
            [
                "",
                f"### C. Skeptic Philologist Critique *(Verdict: `{sk.get('overall_verdict')}` → Status: `{sk.get('recommended_hypothesis_status')}`)*",
                "",
                str(sk.get("summary") or ""),
                "",
            ]
        )
        if sk.get("challenges"):
            lines.append("**Adversarial Checks Raised:**")
            for ch in sk["challenges"]:
                if isinstance(ch, dict):
                    lines.append(f"- `[{ch.get('severity', 'med')}]` **{ch.get('check', 'audit')}**: {ch.get('detail', '')}")
                else:
                    lines.append(f"- {ch}")
        if sk.get("surviving_leads"):
            lines.append("")
            lines.append("**Surviving Leads:**")
            for sl in sk["surviving_leads"]:
                lines.append(f"- {sl}")
        if sk.get("debunked_claims"):
            lines.append("")
            lines.append("**Debunked / Overstated Claims:**")
            for dc in sk["debunked_claims"]:
                lines.append(f"- {dc}")

    if rep.get("recommended_sources_to_pull"):
        lines.extend(["", "### D. Recommended External Sources / IIIF Scans to Pull Next"])
        for src in rep["recommended_sources_to_pull"]:
            if isinstance(src, dict):
                lines.append(f"- **{src.get('title', 'Source')}** — {src.get('rationale', '')} (`{src.get('manifest_url') or src.get('url') or ''}`)")
            else:
                lines.append(f"- {src}")
    if rep.get("open_questions_for_domain_expert"):
        lines.extend(["", "### E. Open Questions for a Domain Specialist"])
        for q in rep["open_questions_for_domain_expert"]:
            lines.append(f"- {q}")
    lines.extend(["", "### F. Reproducible Tool Trace"])
    for t in res.get("trace") or []:
        lines.append(f"- **Step {t.get('step')}** `{t.get('tool', 'error')}` — {t.get('thought') or t.get('error', '')}")
    return "\n".join(lines) + "\n"
