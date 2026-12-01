"""Autonomous Philological Researcher: discovers high-value leads, drafts research plans,
executes verifiable investigations, and writes Markdown Lab Reports with strict
Primary Evidence vs. AI Hypothesis provenance separation.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rediscover.core.llm.client import LLMRouter
from rediscover.core.llm.dossier import analyze_cluster
from rediscover.core.recipes import extract_recipe_diff, get_cross_dataset_bridges
from rediscover.core.spatiotemporal import compute_spatiotemporal_map
from rediscover.core.store import RediscoverStore
from rediscover.domains.syriac.corpus import SyriacEtymonIndex


def propose_research_plan(
    store: RediscoverStore,
    syriac_index: SyriacEtymonIndex | None = None,
    domain: str = "arabic_premodern",
    max_targets: int = 8,
    strategy: str = "balanced",
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Inspect the live corpus graph and propose a structured, evidence-backed research plan.

    Strategies:
      - 'balanced': top unattested dictionary terms, unrecorded variants, and 3-way dataset bridges
      - 'cooccurring_hotspots': unsolved unknown words appearing close together in the same passages/recipes or guild
      - 'manuscript': remaining open words inside one specific (or nearly-complete) manuscript + its cross-linked witnesses
    """
    from rediscover.core.manuscripts import (
        find_cooccurring_unknown_hotspots,
        get_manuscript_workbench,
        list_manuscript_progress,
    )

    plan_id = f"plan_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    leads: list[dict[str, Any]] = []
    seen_cids: set[int] = set()
    extra_meta: dict[str, Any] = {"strategy": strategy}

    def _add_lead(cluster: dict[str, Any], stream: str, rationale: str) -> None:
        cid = int(cluster["cluster_id"])
        if cid in seen_cids or len(leads) >= max_targets:
            return
        seen_cids.add(cid)
        syriac_hits = (
            syriac_index.lookup_arabic_cognates([cluster["canonical_form"]], max_results=2)
            if syriac_index and domain == "arabic_premodern"
            else []
        )
        leads.append(
            {
                "cluster_id": cid,
                "canonical_form": cluster["canonical_form"],
                "romanized": cluster["romanized"],
                "variant_key": cluster["variant_key"],
                "doc_count": int(cluster["doc_count"]),
                "dict_status": cluster.get("dict_status") or "unchecked",
                "has_dossier": bool(cluster.get("english_gloss")),
                "english_gloss": cluster.get("english_gloss") or "",
                "stream": stream,
                "rationale": rationale,
                "syriac_preview": [
                    {"syriac": h["syriac"], "romanized": h["romanized"]} for h in syriac_hits
                ],
            }
        )

    def _cluster_dict(cid: int) -> dict[str, Any] | None:
        r = store.conn.execute(
            """
            SELECT c.cluster_id, c.canonical_form, c.variant_key, c.doc_count, c.dict_status,
                   d.english_gloss, d.transliteration
            FROM clusters c LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE c.cluster_id = ?
            """,
            (cid,),
        ).fetchone()
        if not r:
            return None
        return {
            "cluster_id": int(r["cluster_id"]),
            "canonical_form": r["canonical_form"],
            "variant_key": r["variant_key"],
            "doc_count": int(r["doc_count"]),
            "dict_status": r["dict_status"] or "unchecked",
            "english_gloss": r["english_gloss"] or "",
            "romanized": r["transliteration"] or store._romanize_for_domain(domain, r["canonical_form"]),
        }

    goal_text = (
        "Investigate high-signal unlexicalized / unrecorded-variant / cross-dataset clusters, "
        "produce URI-grounded dossiers with Syriac & spatiotemporal context, and document findings "
        "with strict separation of Primary Witness Evidence vs. AI Working Hypotheses."
    )

    if strategy == "manuscript":
        target_doc = doc_id
        if not target_doc:
            prog = list_manuscript_progress(store, domain=domain, sort="closest", limit=15)
            for it in prog.get("items") or []:
                if it["open_terms"] >= 1:
                    target_doc = it["doc_id"]
                    break
        if target_doc:
            wb = get_manuscript_workbench(store, target_doc, limit_words=max_targets * 2, limit_hotspots=4)
            doc_info = wb["document"]
            extra_meta["doc_id"] = target_doc
            extra_meta["manuscript_progress"] = wb["progress"]
            extra_meta["hotspot_passages"] = wb["hotspot_passages"][:3]
            extra_meta["crosslinked_manuscripts"] = wb["crosslinked_manuscripts"][:5]
            goal_text = (
                f"Complete manuscript '{doc_info['title']}' ({target_doc} — currently {wb['progress']['pct_complete']}% solved, "
                f"{wb['progress']['open_terms']} open terms remaining) by researching its unsolved words and cross-linked witnesses."
            )
            for w in wb["open_words"][:max_targets]:
                peers = ", ".join(p["doc_id"] for p in w.get("other_docs", [])[:3])
                _add_lead(
                    w,
                    "manuscript_completion",
                    f"Unsolved in {target_doc} ({w['in_doc_occs']}× in MS; {w['dict_status']})"
                    + (f" — cross-links to {peers}" if peers else ""),
                )
    elif strategy == "cooccurring_hotspots":
        hs = find_cooccurring_unknown_hotspots(store, domain=domain, max_targets=max_targets)
        extra_meta["hotspot_passages"] = hs.get("hotspot_passages") or []
        goal_text = (
            f"Crack a tightly connected cluster of {len(hs['cluster_ids'])} co-occurring unknown terms "
            "that sit close together in the same recipes/passages and Ingredient Guild so shared context helps decipher them together."
        )
        for cid in hs.get("cluster_ids") or []:
            cd = _cluster_dict(cid)
            if cd:
                _add_lead(cd, "cooccurring_hotspot", hs["rationales"].get(cid, "Co-occurs with unsolved mystery words."))

    if strategy == "balanced" or len(leads) < max(1, min(3, max_targets)):
        # Lead Stream 1: Unattested in Official Dictionaries (or Unrecorded Variants) in >= 2 clean manuscripts!
        unattested = store.top_clusters(
            domain=domain,
            limit=40,
            exclude_near_known=True,
            min_docs=2,
            dict_status="unattested",
        )
        unrec_var = store.top_clusters(
            domain=domain,
            limit=30,
            exclude_near_known=True,
            min_docs=2,
            min_variants=2,
            dict_status="unrecorded_variant",
        )
        fallback_rare = store.top_clusters(
            domain=domain,
            limit=40,
            exclude_near_known=True,
            min_docs=2,
            max_docs=8,
            min_variants=1,
        )

        for c in unattested:
            if not c.get("english_gloss"):
                _add_lead(
                    c,
                    "unattested_in_dictionaries",
                    f"Absent from official dictionaries (exact & dotless rasm) yet independently attested across {c['doc_count']} manuscripts.",
                )
                if len(leads) >= max(3, max_targets // 2):
                    break

        for c in unrec_var:
            if not c.get("english_gloss"):
                _add_lead(
                    c,
                    "unrecorded_scribal_variant",
                    f"Exact spelling absent from official dictionaries with {len(c.get('variant_forms') or {})} orthographies across {c['doc_count']} manuscripts.",
                )
                if len(leads) >= int(max_targets * 0.75):
                    break

        bridges = get_cross_dataset_bridges(store, domain=domain, limit=40)["bridges"]
        for b in bridges:
            if b.get("n_sources", 0) >= 3 and not b.get("english_gloss"):
                _add_lead(
                    b,
                    "cross_dataset_bridge",
                    f"Bridges {b['n_sources']} distinct datasets ({', '.join(b.get('source_types', []))}) across {b['doc_count']} witnesses.",
                )

        for c in fallback_rare:
            if not c.get("english_gloss"):
                _add_lead(
                    c,
                    "rare_multivariant_mystery",
                    f"Rare multi-variant cluster ({c['doc_count']} docs) awaiting English dossier & recipe diff.",
                )

    ocr_suggestions = [
        {
            "title": "Wellcome MS Arabic 9 (folios 10–15 continuation)",
            "manifest_url": "https://iiif.wellcomecollection.org/presentation/f6bhehmh",
            "reason": "Continue Arabic pharmacopoeia already yielding 13 cross-linked clusters (chamomile, mugwort, compresses).",
        },
        {
            "title": "Wellcome MS Arabic 47 pt. 2 (Ibn Sina medical MS)",
            "manifest_url": "https://iiif.wellcomecollection.org/presentation/h2c9cn98",
            "reason": "High-value medieval Naskh medical witness for cross-manuscript variant verification.",
        },
        {
            "title": "Wellcome al-Razi Kitab Manafi' al-Aghdhiya (Foods & Dietetics)",
            "manifest_url": "https://iiif.wellcomecollection.org/presentation/s7mswaue",
            "reason": "Expands the Cookbooks & Dietetics corpus with al-Razi's classic food-medicine treatise.",
        },
    ]

    return {
        "plan_id": plan_id,
        "domain": domain,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "goal": goal_text,
        "target_count": len(leads),
        "targets": leads,
        "ocr_expansion_suggestions": ocr_suggestions,
        **extra_meta,
    }


def execute_research_plan(
    store: RediscoverStore,
    router: LLMRouter,
    reports_dir: Path,
    plan: dict[str, Any],
    syriac_index: SyriacEtymonIndex | None = None,
    model: str | None = None,
    run_llm: bool = True,
    on_progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Execute a proposed research plan and write a citable Markdown + JSON Lab Report."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    plan_id = plan.get("plan_id") or f"plan_{int(time.time())}"
    domain = plan.get("domain") or "arabic_premodern"
    targets = plan.get("targets") or []
    chosen_model = model or (router.pick_best_model(role="dossier") if run_llm else "deterministic-only")

    findings: list[dict[str, Any]] = []
    total = max(1, len(targets))

    for idx, t in enumerate(targets, 1):
        cid = int(t["cluster_id"])
        rom = t.get("romanized") or t.get("canonical_form")
        if on_progress:
            on_progress((idx - 1) / total, f"[{idx}/{total}] Investigating {rom} ({t.get('stream')})...")

        detail = store.cluster_detail(cid)
        if not detail:
            continue

        # 1. Run Lemonade dossier if missing and run_llm=True
        dossier = detail.get("dossier")
        if run_llm and (not dossier or not dossier.get("english_gloss")):
            try:
                dossier = analyze_cluster(
                    store=store,
                    router=router,
                    cluster_id=cid,
                    model=chosen_model,
                    include_embeddings=False,
                )
                detail = store.cluster_detail(cid) or detail
            except Exception as exc:
                dossier = {"error": str(exc)}

        # 2. Deterministic Spatiotemporal Spread
        try:
            trail = compute_spatiotemporal_map(store, domain=domain, cluster_id=cid)
            regions = sorted({s["region"] for s in trail.get("migration_stops", []) if s.get("region")})
            earliest = next((s["date_ah"] for s in trail.get("migration_stops", []) if s.get("date_ah")), None)
        except Exception:
            regions, earliest = [], None

        # 3. Deterministic Recipe Diff core co-ingredients
        try:
            rdiff = extract_recipe_diff(store, cluster_id=cid, max_versions=6)
            core_ing = [x["romanized"] for x in (rdiff.get("core_ingredients") or [])[:6]]
        except Exception:
            core_ing = []

        # 4. Deterministic Syriac Cognates
        syriac_hits = (
            syriac_index.lookup_arabic_cognates(
                [detail["canonical_form"]] + list((detail.get("variant_forms") or {}).keys())[:3],
                max_results=3,
            )
            if syriac_index and domain == "arabic_premodern"
            else []
        )

        # Build strictly separated Evidence vs. Hypothesis finding record
        witnesses = [
            {
                "doc_id": doc["doc_id"],
                "date_ah": doc.get("date_ah"),
                "region": doc.get("region") or "",
                "occurrences": doc.get("stored_occs", 1),
            }
            for doc in (detail.get("documents") or [])[:10]
        ]
        sample_snips = [
            {
                "doc_id": o["doc_id"],
                "passage_key": o.get("passage_key", ""),
                "surface_form": o["surface_form"],
                "ocr_suspect": bool(o.get("ocr_suspect")),
                "snippet": f"{o['context_before'][-60:]} 【{o['surface_form']}】 {o['context_after'][:60]}".strip(),
            }
            for o in (detail.get("occurrences") or [])[:3]
        ]

        findings.append(
            {
                "cluster_id": cid,
                "stream": t.get("stream", ""),
                "rationale": t.get("rationale", ""),
                "primary_evidence": {
                    "canonical_form": detail["canonical_form"],
                    "romanized": detail["romanized"],
                    "variant_key": detail["variant_key"],
                    "variant_forms": detail["variant_forms"],
                    "doc_count": detail["doc_count"],
                    "total_occurrences": detail["total_occurrences"],
                    "attestation_kind": detail["attestation_kind"],
                    "dict_status": detail.get("dict_status", "unchecked"),
                    "earliest_date_ah": earliest,
                    "regions": regions,
                    "core_co_ingredients": core_ing,
                    "syriac_cognates": [
                        {"syriac": h["syriac"], "romanized": h["romanized"], "match_type": h["match_type"]}
                        for h in syriac_hits
                    ],
                    "witnesses": witnesses,
                    "sample_attestations": sample_snips,
                },
                "ai_hypothesis": {
                    "model_used": (dossier or {}).get("model_used", chosen_model),
                    "human_verified": False,
                    "english_gloss": (dossier or {}).get("english_gloss", ""),
                    "category": (dossier or {}).get("category", ""),
                    "is_mystery": bool((dossier or {}).get("is_mystery")),
                    "confidence": (dossier or {}).get("confidence", ""),
                    "summary": (dossier or {}).get("summary", ""),
                    "etymology_and_variants": (dossier or {}).get("etymology_and_variants", ""),
                },
            }
        )

    # Render clean, publishable Markdown Lab Report
    md_lines = [
        f"# Rediscover Autonomous Research Report — `{plan_id}`",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Domain:** `{domain}`",
        f"- **Targets Investigated:** {len(findings)}",
        f"- **AI Hypothesis Model:** `{chosen_model}` *(all AI interpretations are strictly separated from Primary Witness Evidence and marked `human_verified: false`)*",
        "",
        f"> **Research Goal:** {plan.get('goal', '')}",
        "",
        "---",
        "",
    ]
    for idx, f in enumerate(findings, 1):
        ev = f["primary_evidence"]
        hyp = f["ai_hypothesis"]
        vars_str = ", ".join(f"`{k}` ({v}×)" for k, v in list(ev["variant_forms"].items())[:6])
        syr_str = (
            ", ".join(f"{s['romanized']} (`{s['syriac']}`, {s['match_type']})" for s in ev["syriac_cognates"])
            if ev["syriac_cognates"]
            else "None indexed"
        )
        wits_str = ", ".join(
            f"`{w['doc_id']}` ({w['date_ah']} AH)" if w.get("date_ah") else f"`{w['doc_id']}`"
            for w in ev["witnesses"][:6]
        )
        md_lines.extend(
            [
                f"## {idx}. {ev['romanized']} (`{ev['canonical_form']}`) — `{ev['dict_status']}`",
                f"*Lead stream: `{f['stream']}` — {f['rationale']}*",
                "",
                "### A. Primary Witness Evidence (Deterministic & Reproducible)",
                f"- **Rasm / Variant Key:** `{ev['variant_key']}` | **Attestation:** `{ev['attestation_kind']}` across **{ev['doc_count']}** witnesses ({ev['total_occurrences']} hits)",
                f"- **Unified Variants:** {vars_str}",
                f"- **Earliest Dated Witness:** {str(ev['earliest_date_ah']) + ' AH' if ev['earliest_date_ah'] else 'Undated'} | **Regions:** {', '.join(ev['regions']) or 'Unspecified'}",
                f"- **Core Co-Occurring Guild Terms:** {', '.join(ev['core_co_ingredients']) or '—'}",
                f"- **Digital Syriac Corpus Cognates:** {syr_str}",
                f"- **Witness URIs:** {wits_str}",
                "",
            ]
        )
        for s in ev["sample_attestations"][:2]:
            warn = " *(⚠ Auto-flagged Suspect OCR)*" if s["ocr_suspect"] else ""
            md_lines.append(f"  - `{s['doc_id']}` (`{s['passage_key']}`){warn}: {s['snippet']}")
        md_lines.extend(
            [
                "",
                f"### B. AI Working Hypothesis *(Model: `{hyp['model_used']}`, `human_verified: false`)*",
                f"- **Proposed Gloss:** **{hyp['english_gloss'] or '(not yet generated)'}** (`{hyp['category'] or 'unclassified'}`, confidence: `{hyp['confidence'] or 'n/a'}`, mystery: `{hyp['is_mystery']}`)",
                f"- **Summary:** {hyp['summary'] or '—'}",
                f"- **Etymology & Variant Notes:** {hyp['etymology_and_variants'] or '—'}",
                "",
                "---",
                "",
            ]
        )

    md_path = reports_dir / f"{plan_id}.md"
    json_path = reports_dir / f"{plan_id}.json"
    md_text = "\n".join(md_lines)
    md_path.write_text(md_text, encoding="utf-8")
    report_payload = {
        "plan_id": plan_id,
        "domain": domain,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "goal": plan.get("goal", ""),
        "model_used": chosen_model,
        "markdown_path": str(md_path),
        "finding_count": len(findings),
        "findings": findings,
    }
    json_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if on_progress:
        on_progress(1.0, f"Saved Research Report {plan_id} ({len(findings)} investigated targets)")
    return {
        "plan_id": plan_id,
        "markdown_path": str(md_path),
        "json_path": str(json_path),
        "finding_count": len(findings),
        "summary": f"Research report {plan_id} complete ({len(findings)} targets documented)",
    }


def list_research_reports(reports_dir: Path) -> list[dict[str, Any]]:
    """List saved autonomous research lab reports (both `agent_*.json` and `plan_*.json`, newest first)."""
    if not reports_dir.exists():
        return []
    files = sorted(
        [*reports_dir.glob("plan_*.json"), *reports_dir.glob("agent_*.json")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:40]
    out: list[dict[str, Any]] = []
    for jp in files:
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
            is_agent = jp.name.startswith("agent_") or d.get("kind") == "agentic"
            sk = d.get("skeptic_review") if isinstance(d.get("skeptic_review"), dict) else {}
            rep = d.get("report") if isinstance(d.get("report"), dict) else {}
            out.append(
                {
                    "plan_id": d.get("plan_id") or d.get("run_id") or jp.stem,
                    "kind": "agentic" if is_agent else "plan",
                    "domain": d.get("domain", "arabic_premodern"),
                    "generated_at": d.get("generated_at", ""),
                    "title": rep.get("title") or "",
                    "goal": d.get("goal", ""),
                    "model_used": d.get("model_used", ""),
                    "finding_count": int(d.get("finding_count", d.get("steps_taken", 0))),
                    "verdict": rep.get("verdict", ""),
                    "skeptic_verdict": sk.get("overall_verdict", ""),
                    "markdown_path": str(jp.with_suffix(".md")),
                }
            )
        except Exception:
            continue
    return out
