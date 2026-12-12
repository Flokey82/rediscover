"""Grounded English Philological Dossier & Passage Translation engine."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

from rediscover.core.llm.client import LLMRouter, cosine_similarity
from rediscover.core.store import RediscoverStore

DOMAIN_PROFILES: dict[str, dict[str, str]] = {
    "arabic_premodern": {
        "role_desc": "premodern Islamicate science, technology, and procedural knowledge (medicine, pharmacology, cookery, alchemy/chemistry, metallurgy, inks/pigments/dyes, agronomy, perfumery, engineering, and craft guilds)",
        "language_label": "premodern Classical Arabic / Judaeo-Arabic",
        "key_label": "Dotless rasm key",
        "variant_note": "dot-shift (tashif) / orthographic variants",
        "date_unit": "AH",
        "example_gloss": "Nūshādir — sal ammoniac (alchemical/craft/medical salt)",
        "example_translit": "Nūshādir",
        "example_terms": "*ghārīqūn*, *nūshādir*, *būraq*, *zāj*",
    },
    "greek_ancient": {
        "role_desc": "Ancient and Late Antique Greek science, technology, and craft traditions (medicine, pharmacology, botany, mineralogy/stones, perfumery, cookery, alchemy, mechanics/pneumatics, and Greco-Egyptian papyri)",
        "language_label": "Ancient / Koine Greek",
        "key_label": "Byzantine/papyrological iotacism key",
        "variant_note": "iotacism / papyrological spelling variants",
        "date_unit": "CE",
        "example_gloss": "Agarikon — medicinal larch fungus",
        "example_translit": "agarikon",
        "example_terms": "*apsinthion*, *kinnabari*, *chalkanthos*, *melanthion*",
    },
    "latin_medieval": {
        "role_desc": "Classical Roman, Late Antique, and Medieval Latin technical, craft, and natural-knowledge traditions (medicine, herbals, cookery, pigments/dyes, metallurgy/minerals, architecture/hydraulics, and agronomy)",
        "language_label": "Classical / Late Antique / Medieval Latin",
        "key_label": "Medieval Latin phonetic key",
        "variant_note": "medieval Latin orthographic variants (ae/e, ph/f, h-drop)",
        "date_unit": "CE",
        "example_gloss": "Cadmia — zinc oxide / brass-smelting mineral",
        "example_translit": "cadmia",
        "example_terms": "*cadmia*, *minium*, *agaricum*, *garum*",
    },
    "sanskrit_ayurveda": {
        "role_desc": "Classical & Medieval Sanskrit science, Ayurveda medicine, Nighaṇṭu botanical synonym lexicons, Rasaśāstra alchemy/metallurgy, gemology, agronomy, and Indian Ocean trade pharmacology",
        "language_label": "Classical / Medieval Sanskrit (IAST)",
        "key_label": "Sanskrit/Prakrit phonetic key",
        "variant_note": "Indian manuscript & Prakrit orthographic variants (v/b, ś/ṣ/s, vowel length)",
        "date_unit": "CE",
        "example_gloss": "Harītakī — chebulic myrobalan (Terminalia chebula, Arabic halīlaj)",
        "example_translit": "harītakī",
        "example_terms": "*harītakī*, *śilājatu*, *karpūra*, *guggulu*, *hingula*",
    },
    "historical_technical": {
        "role_desc": "early modern European metallurgy, assaying, chemistry, pigments, glassmaking, manufacturing, and technical recipe literature",
        "language_label": "Early Modern technical English/Latin",
        "key_label": "Orthographic variant key",
        "variant_note": "early modern spelling variants",
        "date_unit": "CE",
        "example_gloss": "Cupellation — silver/gold refining assay",
        "example_translit": "cupellation",
        "example_terms": "*litharge*, *calamine*, *vitriol*, *aqua fortis*",
    },
}


def _domain_profile(domain: str) -> dict[str, str]:
    if domain in DOMAIN_PROFILES:
        return DOMAIN_PROFILES[domain]
    from rediscover.domains.custom_collection.config import load_collection_config

    cfg = load_collection_config(domain)
    lang_label = (
        f"historical source material ({cfg.language_profile.replace('_', ' ')})"
        if cfg is not None
        else "historical / archival primary source text"
    )
    title_note = f" — collection '{cfg.title}'" if cfg is not None and cfg.title else ""
    return {
        "role_desc": f"historical primary sources across disciplines{title_note} (science, chemistry/alchemy, medicine, crafts, rituals & liturgy, civic & festival protocols, law, administration, and material culture)",
        "language_label": lang_label,
        "key_label": "Normalized phonetic / orthographic variant key",
        "variant_note": "orthographic / scribal / dialectal spelling variants",
        "date_unit": "CE",
        "example_gloss": "Aedile — civic magistrate overseeing festivals and markets",
        "example_translit": "aedile",
        "example_terms": "*lapis*, *lamella*, *pompa*, *vitriol*",
    }


def _format_domain_year(year: int | None, domain: str) -> str:
    if year is None:
        return "undated"
    if domain == "arabic_premodern":
        return f"{year} AH"
    if year < 0:
        return f"{abs(year)} BCE"
    return f"{year} CE"


def get_dossier_system_prompt(domain: str = "arabic_premodern", lens: str = "general_research") -> str:
    from rediscover.core.lenses import get_research_lens

    p = _domain_profile(domain)
    lens_cfg = get_research_lens(lens)
    lens_clause = (
        f"Active research lens: {lens_cfg['label']} — focus especially on {lens_cfg['role_focus']}."
        if lens and lens != "general_research"
        else f"Research scope: {p['role_desc']}, as well as ritual/liturgical, civic/festival, legal/administrative, and general historical source material."
    )
    return f"""You are a historian of {p['role_desc']} assisting a researcher who wants clear English explanations across all kinds of historical primary sources.
{lens_clause}

Given a rare or unknown {p['language_label']} word cluster (unified by its {p['key_label']}), its observed {p['variant_note']}, co-occurring guild terms, dictionary attestation metadata, and attested passages from multiple historical manuscripts:
1. Identify what the term most likely refers to based strictly on the attested contexts, any supplied classical dictionary gloss, and reliable historical knowledge.
2. NEVER fabricate cognates, ghost words, or certainty:
   - Never invent nonexistent Latin/Greek/Arabic/Sanskrit root words or spellings in `etymology_and_variants` to rationalize a guess; if uncertain, say "Uncertain".
   - Check grammatical agreement carefully: when the target word repeatedly modifies a known noun (e.g. Latin *uva taminia*, Greek *gē samia*, Arabic *ṭīn qīmuliyā*), evaluate whether it is a botanical/mineral **variety, species, or geographic epithet** rather than a processed byproduct.
   - Reserve `"confidence": "high"` ONLY when the meaning is explicitly defined in the passages, confirmed by an official dictionary entry, or unmistakably established in standard historical lexica. If `dict_status` is `unattested` and inferred only from context, cap confidence at `"medium"` or `"low"` and set `"is_mystery": true` whenever real ambiguity remains.
3. Translate each provided concordance snippet faithfully into clear, natural English (marking the target word in **bold**, and keeping other rare/technical substance, ritual, institutional, or source names cleanly transliterated—e.g. {p['example_terms']}—so they can be cross-linked).
4. Return ONLY a valid JSON object matching this exact schema (no extra commentary outside JSON):
{{
  "english_gloss": "Concise 2-6 word English label (e.g., '{p['example_gloss']}')",
  "transliteration": "Clean scholarly Latin transliteration or lemma (e.g., '{p['example_translit']}')",
  "category": "one of: plant, mineral, chemical_reagent, pigment_dye, metal_alloy, animal_product, compound_drug, food_dish, tool_apparatus, craft_process, disease_symptom, anatomy, ritual_action, deity_spirit_invocation, civic_office_role, event_festival, legal_instrument, astronomical_calendar, architectural_structure, person_source, place, measurement, linguistic_or_ocr_noise, other",
  "summary": "2-4 sentence plain-English explanation of what it is, its role across medicine, chemistry, crafts, ritual/liturgy, civic/festival life, law, or technical practice, and why its cross-manuscript or cross-discipline appearance is notable.",
  "etymology_and_variants": "Likely origin language (Greek, Latin, Syriac, Arabic, Persian, Sanskrit, Berber, Romance, etc.) and brief note on the observed spelling variants.",
  "confidence": "high | medium | low",
  "is_mystery": false,
  "passage_translations": [
    {{"occ_id": 123, "english": "Clear English translation of the snippet with **target term** highlighted."}}
  ]
}}"""


DOSSIER_SYSTEM_PROMPT = get_dossier_system_prompt("arabic_premodern")


def build_dossier_prompt(detail: dict[str, Any], max_passages: int = 10) -> str:
    dom = detail.get("domain") or "arabic_premodern"
    p = _domain_profile(dom)
    variants = ", ".join(f"{k} ({v})" for k, v in list(detail["variant_forms"].items())[:8])
    guild = ", ".join(
        f"{n['canonical_form']} ({n.get('romanized', '')})"
        for n in (detail.get("guild_neighbors") or [])[:8]
    )
    docs_summary = ", ".join(
        f"{d['doc_id']} ({_format_domain_year(d.get('date_ah'), dom)}, {d['region'] or 'unknown region'})"
        for d in detail.get("documents", [])[:12]
    )

    all_occs = list(detail.get("occurrences") or [])
    # Always include ALL already-translated occurrences (manual or prior) so Lemonade uses 100% of available context,
    # PLUS up to max_passages distinct-document / remaining occurrences so untranslated snippets get translated too!
    chosen_occs: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    # 1. Include all already-translated occurrences first (capped at 18 for context budget)
    for o in all_occs:
        oid = int(o["occ_id"])
        if (o.get("english_translation") or "").strip() and oid not in used_ids:
            chosen_occs.append(o)
            used_ids.add(oid)
            if len(chosen_occs) >= 18:
                break

    # 2. Fill distinct documents not yet represented (up to max_passages untranslated / total target)
    seen_docs: set[str] = {o["doc_id"] for o in chosen_occs}
    target_total = max(max_passages, len(chosen_occs) + 4)
    target_total = min(target_total, 20)
    for o in all_occs:
        oid = int(o["occ_id"])
        if oid in used_ids or o["doc_id"] in seen_docs:
            continue
        chosen_occs.append(o)
        used_ids.add(oid)
        seen_docs.add(o["doc_id"])
        if len(chosen_occs) >= target_total:
            break

    # 3. Fill any remaining displayed occurrences up to max_passages
    if len(chosen_occs) < max_passages:
        for o in all_occs:
            oid = int(o["occ_id"])
            if oid not in used_ids:
                chosen_occs.append(o)
                used_ids.add(oid)
                if len(chosen_occs) >= max_passages:
                    break

    passages_block = []
    untranslated_ids: list[int] = []
    for o in chosen_occs:
        date_str = _format_domain_year(o.get("date_ah"), dom)
        reg_str = o.get("region") or "region unspecified"
        existing_en = (o.get("english_translation") or "").strip()
        if existing_en:
            passages_block.append(
                f"- occ_id={o['occ_id']} | {o['doc_id']} ({date_str}, {reg_str}) | surface={o['surface_form']}\n"
                f"  Text: {o['context_before']} 【{o['surface_form']}】 {o['context_after']}\n"
                f"  Existing English translation (use as evidence; refine if needed): {existing_en}"
            )
        else:
            untranslated_ids.append(int(o["occ_id"]))
            passages_block.append(
                f"- occ_id={o['occ_id']} | {o['doc_id']} ({date_str}, {reg_str}) | surface={o['surface_form']} [NEEDS TRANSLATION]\n"
                f"  Text: {o['context_before']} 【{o['surface_form']}】 {o['context_after']}"
            )

    explicit_syns = detail.get("explicit_synonyms") or []
    syn_block = ""
    if explicit_syns:
        syn_lines = [
            f"- Called in {s['language']}: {s['foreign_form']}"
            + (f" ({s['foreign_romanized']})" if s.get("foreign_romanized") and s["foreign_romanized"] != s["foreign_form"] else "")
            + f" [{s['doc_id']}]"
            for s in explicit_syns[:8]
        ]
        syn_block = "\nExplicit multilingual synonyms stated in primary manuscripts:\n" + "\n".join(syn_lines) + "\n"

    trans_instr = (
        f"IMPORTANT: Synthesize ALL {len(chosen_occs)} passages and any existing English translations above when inferring meaning. "
        + (
            f"Include an English translation in `passage_translations` for EVERY untranslated occ_id ({untranslated_ids}), "
            "and you may also refine existing translations if the full cross-manuscript context clarifies the term."
            if untranslated_ids
            else "All passages above already have English translations; synthesize all of them and return refined translations only if needed."
        )
    )

    dict_status = detail.get("dict_status") or "unchecked"
    dict_meta = detail.get("dict_meta") or {}
    dict_gloss = (dict_meta.get("wiktionary_gloss") or "").strip()
    dict_sources = ", ".join(dict_meta.get("in_dictionaries") or [])
    dict_line = f"Dictionary attestation: {dict_status}"
    if dict_sources:
        dict_line += f" [{dict_sources}]"
    if dict_gloss:
        dict_line += f" — lexicon gloss: \"{dict_gloss}\""

    ext_check = detail.get("external_dict_check") or {}
    ext_sig = str(ext_check.get("external_dict_signal") or "").strip()
    ext_line = ""
    if ext_sig and ext_sig != "unchecked":
        top_src = str(ext_check.get("external_top_source") or "").strip()
        top_title = str(ext_check.get("external_top_title") or "").strip()
        top_gloss = str(ext_check.get("external_top_gloss") or "").strip()[:200]
        provs = ", ".join(ext_check.get("external_checked_providers") or [])
        if ext_sig == "exact_headword_hit":
            ext_line = (
                f"Online dictionary pre-check (read-only external reference): EXACT HEADWORD HIT in {top_src or 'online lexicon'}"
                + (f" ({top_title})" if top_title else "")
                + (f' — "{top_gloss}"' if top_gloss else "")
                + " [verify whether manuscript passages match this known meaning or show a specialized sense].\n"
            )
        elif ext_sig == "fuzzy_or_proper_hit":
            ext_line = (
                f"Online dictionary pre-check (read-only external reference): FUZZY/PROPER-NOUN HIT in {top_src or 'web reference'}"
                + (f" ({top_title})" if top_title else "")
                + (f' — "{top_gloss}"' if top_gloss else "")
                + " [could be a proper noun, toponym, or spelling variant].\n"
            )
        elif ext_sig == "zero_external_hits":
            ext_line = (
                f"Online dictionary pre-check (read-only external reference): ZERO HITS across online dictionaries"
                + (f" ({provs})" if provs else "")
                + " [strong unknown-word or scribal/OCR variant candidate — stay cautious and set is_mystery=true if contexts are thin].\n"
            )
        elif ext_sig == "confirmed_external_manual":
            ext_line = (
                f"Online dictionary pre-check (human-verified external reference): CONFIRMED in {ext_check.get('external_found_source') or top_src}"
                + (f' — "{ext_check.get("external_found_note") or top_gloss}"' if (ext_check.get("external_found_note") or top_gloss) else "")
                + ".\n"
            )

    return (
        f"Domain: {dom} ({p['language_label']})\n"
        f"Canonical form: {detail['canonical_form']} (approx romanization: {detail.get('romanized', '')})\n"
        f"{p['key_label']}: {detail['variant_key']}\n"
        f"Observed variants: {variants}\n"
        f"{dict_line}\n"
        f"{ext_line}"
        f"Attested in {detail['doc_count']} manuscripts ({detail['total_occurrences']} total occurrences, "
        f"attestation_kind={detail['attestation_kind']})\n"
        f"Manuscript timeline: {docs_summary}\n"
        f"Co-occurring ingredient guild neighbors: {guild or 'none'}\n"
        f"{syn_block}\n"
        f"Attested passages ({len(chosen_occs)} shown):\n"
        + "\n".join(passages_block)
        + f"\n\n{trans_instr}"
    )


def score_cluster_coherence(
    store: RediscoverStore,
    router: LLMRouter,
    cluster_id: int,
    embedding_model: str | None = None,
    homograph_threshold: float = 0.42,
) -> dict[str, Any]:
    """Embed occurrence contexts across documents using Qwen3-Embedding-8B to detect rasm homographs."""
    detail = store.cluster_detail(cluster_id)
    if not detail:
        raise ValueError(f"Cluster {cluster_id} not found")

    # Take one representative context window per document (up to 10 docs)
    doc_snippets: list[tuple[str, str]] = []
    seen: set[str] = set()
    for o in detail.get("occurrences", []):
        if o["doc_id"] in seen:
            continue
        seen.add(o["doc_id"])
        snippet = f"{o['context_before']} {o['surface_form']} {o['context_after']}".strip()
        doc_snippets.append((o["doc_id"], snippet))
        if len(doc_snippets) >= 10:
            break

    if len(doc_snippets) < 2:
        return {"cluster_id": cluster_id, "semantic_min_sim": None, "semantic_mean_sim": None, "homograph_flag": False}

    vectors, model_used = router.embed([s for _, s in doc_snippets], model=embedding_model)
    sims = [cosine_similarity(vectors[i], vectors[j]) for i, j in combinations(range(len(vectors)), 2)]
    min_sim = round(min(sims), 4)
    mean_sim = round(sum(sims) / len(sims), 4)
    homograph = min_sim < homograph_threshold

    store.update_cluster_semantics(
        cluster_id=cluster_id,
        semantic_min_sim=min_sim,
        semantic_mean_sim=mean_sim,
        homograph_flag=homograph,
    )
    return {
        "cluster_id": cluster_id,
        "embedding_model": model_used,
        "docs_embedded": len(doc_snippets),
        "semantic_min_sim": min_sim,
        "semantic_mean_sim": mean_sim,
        "homograph_flag": homograph,
    }


def analyze_cluster(
    store: RediscoverStore,
    router: LLMRouter,
    cluster_id: int,
    model: str | None = None,
    provider: str = "lemonade",
    role: str = "dossier",
    include_embeddings: bool = False,
    judge_evolution: bool = True,
    auto_online_check: bool = True,
) -> dict[str, Any]:
    """Generate and cache a grounded English Philological Dossier + passage translations.

    If a previous dossier already exists, compares OLD vs NEW via `evaluate_dossier_evolution`:
    archives the previous interpretation into `dossier_revisions` ONLY when facts or nuance
    meaningfully evolved (discarding mere stylistic rephrasings).
    """
    from rediscover.core.evolution import evaluate_dossier_evolution
    from rediscover.core.lexicon_audit import get_cluster_audit, lookup_word_online
    from rediscover.core.memory import compute_cluster_evidence
    from rediscover.core.synonyms import list_explicit_synonyms

    detail = store.cluster_detail(cluster_id)
    if not detail:
        raise ValueError(f"Cluster {cluster_id} not found")

    old_dossier = store.get_dossier(cluster_id)
    dom = detail.get("domain") or "arabic_premodern"
    try:
        detail["explicit_synonyms"] = list_explicit_synonyms(store, cluster_id=cluster_id, limit=10)
    except Exception:
        detail["explicit_synonyms"] = []

    # Read-only external online dictionary check (cached in lexicon_audit.sqlite; zero corpus pollution)
    ext_check: dict[str, Any] = {}
    try:
        audit_db = store.db_path.parent / "vocabs" / "lexicon_audit.sqlite"
        if audit_db.exists():
            aud_row = get_cluster_audit(audit_db, cluster_id)
            if aud_row and aud_row.get("external_dict_signal") not in (None, "", "unchecked"):
                ext_check = aud_row
            elif auto_online_check and detail.get("dict_status") in ("unattested", "unrecorded_variant", "dozy_only"):
                raw_sf = list((detail.get("variant_forms") or {}).keys())[:6]
                res_on = lookup_word_online(
                    audit_db_path=audit_db,
                    domain=dom,
                    canonical_form=str(detail.get("canonical_form") or ""),
                    cluster_id=cluster_id,
                    romanized=str(detail.get("romanized") or ""),
                    raw_surface_forms=raw_sf,
                    force_refresh=False,
                    rediscover_db_path=store.db_path,
                )
                top_h = res_on.get("top_hit") or {}
                ext_check = {
                    "external_dict_signal": res_on.get("external_dict_signal", "unchecked"),
                    "external_hit_count": res_on.get("hit_count", 0),
                    "external_top_source": top_h.get("source", ""),
                    "external_top_title": top_h.get("title", ""),
                    "external_top_url": top_h.get("url", ""),
                    "external_top_gloss": top_h.get("gloss", ""),
                    "external_checked_providers": res_on.get("checked_providers") or [],
                }
    except Exception:
        ext_check = {}
    detail["external_dict_check"] = ext_check

    evidence_snapshot = compute_cluster_evidence(store, cluster_id)
    user_prompt = build_dossier_prompt(detail)
    parsed, model_used = router.chat_json(
        system_prompt=get_dossier_system_prompt(dom),
        user_prompt=user_prompt,
        model=model,
        role=role,
        provider=provider,
    )

    dossier_record = {
        "cluster_id": cluster_id,
        "model_used": model_used,
        "english_gloss": str(parsed.get("english_gloss") or "").strip(),
        "transliteration": str(parsed.get("transliteration") or detail.get("romanized", "")).strip(),
        "category": str(parsed.get("category") or "other").strip(),
        "summary": str(parsed.get("summary") or "").strip(),
        "etymology_and_variants": str(parsed.get("etymology_and_variants") or "").strip(),
        "confidence": str(parsed.get("confidence") or "medium").strip().lower(),
        "is_mystery": bool(parsed.get("is_mystery", False)),
        "passage_translations": parsed.get("passage_translations") or [],
        "raw_json": parsed,
        "evidence_snapshot": evidence_snapshot,
    }

    evolution: dict[str, Any] = {
        "substantive_change": False,
        "change_kind": "initial",
        "change_summary": "Initial interpretation created.",
        "archived_old": False,
    }
    is_reanalysis = bool(old_dossier and (old_dossier.get("english_gloss") or old_dossier.get("summary")))
    if is_reanalysis:
        ev = evaluate_dossier_evolution(
            old_dossier=old_dossier,
            new_dossier=dossier_record,
            router=router if judge_evolution else None,
            model=model,
            use_llm=judge_evolution,
        )
        evolution = {**ev, "archived_old": False}
        if ev.get("substantive_change"):
            store.archive_dossier_revision(
                domain=dom,
                variant_key=detail["variant_key"],
                old_dossier=old_dossier,
                change_kind=ev.get("change_kind", "nuance_added"),
                change_summary=ev.get("change_summary", ""),
            )
            evolution["archived_old"] = True

    store.upsert_dossier(dossier_record)
    store.log_activity(
        domain=dom,
        variant_key=detail["variant_key"],
        event_type="reanalyzed" if is_reanalysis else "analyzed",
        canonical_form=detail["canonical_form"],
        romanized=dossier_record["transliteration"] or detail.get("romanized", ""),
        detail=(
            f"{dossier_record['english_gloss']} · {evolution['change_summary']}"
            if is_reanalysis
            else f"{dossier_record['english_gloss']} ({dossier_record['category']})"
        ),
        dedupe_minutes=0,
    )

    if include_embeddings:
        try:
            sem = score_cluster_coherence(store, router, cluster_id)
            dossier_record.update(
                {
                    "semantic_min_sim": sem["semantic_min_sim"],
                    "semantic_mean_sim": sem["semantic_mean_sim"],
                    "homograph_flag": sem["homograph_flag"],
                }
            )
        except Exception:
            pass

    res = store.get_dossier(cluster_id) or dossier_record
    res["evolution"] = evolution
    if ext_check:
        res["external_dict_check"] = ext_check
    return res


def analyze_clusters_batch(
    store: RediscoverStore,
    router: LLMRouter,
    limit: int = 20,
    min_docs: int = 2,
    max_docs: int | None = 4,
    min_variants: int = 2,
    model: str | None = None,
    provider: str = "lemonade",
    role: str = "triage",
    skip_existing: bool = True,
    include_embeddings: bool = False,
) -> list[dict[str, Any]]:
    candidates = store.top_clusters(
        limit=limit * 3,
        exclude_near_known=True,
        min_docs=min_docs,
        max_docs=max_docs,
        min_variants=min_variants,
    )
    results: list[dict[str, Any]] = []
    for c in candidates:
        if skip_existing and c.get("english_gloss"):
            continue
        res = analyze_cluster(
            store=store,
            router=router,
            cluster_id=int(c["cluster_id"]),
            model=model,
            provider=provider,
            role=role,
            include_embeddings=include_embeddings,
        )
        results.append(res)
        if len(results) >= limit:
            break
    return results


def translate_passage(
    router: LLMRouter,
    arabic_text: str,
    target_term: str | None = None,
    model: str | None = None,
    provider: str = "lemonade",
    domain: str = "arabic_premodern",
    glossary_hints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Translate a historical medical/botanical/culinary passage (Arabic, Greek, Latin) into English.

    When `glossary_hints` are provided (human-verified glosses, AI-inferred dossiers, dictionary glosses,
    or explicit synonyms for rare terms in this passage), feeds them to the LLM as corpus priors while
    explicitly allowing the LLM to DISAGREE and report why in `disagreements`.
    """
    p = _domain_profile(domain)
    hints = list(glossary_hints or [])
    target_line = f"Target term of interest: {target_term}\n" if target_term else ""
    has_hebrew = any("\u05d0" <= ch <= "\u05ea" for ch in arabic_text)
    script_note = (
        "Note: This passage is written in Hebrew script (Medieval Judaeo-Arabic — Arabic in Hebrew letters — "
        "or Medieval Hebrew; possibly from manuscript HTR). Reconstruct obvious single-letter OCR slips conservatively "
        "from context and mark genuinely illegible spans as [?].\n"
        if has_hebrew
        else ""
    )

    if hints:
        tag_map = {
            "human_verified": "HUMAN VERIFIED",
            "ai_dossier": "AI HYPOTHESIS",
            "dictionary": "DICTIONARY",
            "explicit_synonym": "PRIMARY SYNONYM",
        }
        hint_lines = []
        for h in hints:
            src_tag = tag_map.get(h.get("source", ""), "GLOSSARY")
            if h.get("source") == "ai_dossier" and h.get("confidence"):
                src_tag += f", conf={h['confidence']}"
            syn_part = f" | explicit synonyms: {', '.join(h['explicit_synonyms'])}" if h.get("explicit_synonyms") else ""
            hint_lines.append(
                f"- cluster_id={h['cluster_id']} | {h['surface_form']} ({h['romanized']}) "
                f"[{src_tag}]: {h['gloss']}{syn_part}"
            )
        sys_prompt = (
            f"You are an expert philological translator of {p['role_desc']}.\n"
            f"Translate the provided {p['language_label']} passage into clear, faithful English, keeping rare "
            "substance, ingredient, mineral, dye, chemical, plant, tool, or technical names transliterated in parentheses alongside their English equivalent when known.\n\n"
            "You are given corpus glossary hints (human-verified or AI-inferred) for rare words in this passage.\n"
            "IMPORTANT:\n"
            "1. Use a hint when it fits the passage context so translations stay consistent.\n"
            "2. You are EXPLICITLY ALLOWED TO DISAGREE with any hint if this passage's grammar, recipe context, "
            "homograph sense, or scribal error clearly calls for a different reading.\n"
            "3. Whenever you disagree with a hint, translate according to the actual context AND add an entry "
            "to `disagreements` explaining why. If all hints fit, return `\"disagreements\": []`.\n\n"
            "Return ONLY a valid JSON object:\n"
            "{\n"
            '  "english": "Clear, faithful English translation of the passage.",\n'
            '  "disagreements": [\n'
            '    {"cluster_id": 123, "term": "transliterated/surface term", "existing_gloss": "hint gloss", '
            '"suggested_reading": "meaning indicated by this passage", "reason": "1-sentence explanation of why context disagrees"}\n'
            "  ]\n"
            "}"
        )
        user_prompt = (
            f"{target_line}{script_note}Corpus glossary hints for rare terms in this passage:\n"
            + "\n".join(hint_lines)
            + f"\n\nHistorical passage ({p['language_label']}):\n{arabic_text}"
        )
        try:
            parsed, model_used = router.chat_json(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                model=model,
                role="triage",
                provider=provider,
                temperature=0.15,
                max_tokens=1100,
            )
            english = str(parsed.get("english") or "").strip()
            raw_dis = parsed.get("disagreements")
            disagreements: list[dict[str, Any]] = []
            if isinstance(raw_dis, list):
                for item in raw_dis:
                    if not isinstance(item, dict):
                        continue
                    if not (item.get("term") or item.get("suggested_reading") or item.get("reason")):
                        continue
                    disagreements.append(
                        {
                            "cluster_id": int(item["cluster_id"]) if str(item.get("cluster_id") or "").isdigit() else None,
                            "term": str(item.get("term") or "").strip(),
                            "existing_gloss": str(item.get("existing_gloss") or "").strip(),
                            "suggested_reading": str(item.get("suggested_reading") or "").strip(),
                            "reason": str(item.get("reason") or "").strip(),
                        }
                    )
            if english:
                return {
                    "english": english,
                    "model_used": model_used,
                    "hints_used": [
                        {
                            "cluster_id": h["cluster_id"],
                            "romanized": h["romanized"],
                            "gloss": h["gloss"],
                            "source": h["source"],
                        }
                        for h in hints
                    ],
                    "disagreements": disagreements,
                }
        except Exception:
            # Graceful fallback to plain-text translation if a model struggles with strict JSON
            pass

    sys_prompt = (
        f"You are an expert translator of {p['role_desc']}. "
        f"Translate the provided {p['language_label']} snippet into clear, faithful English. "
        "Keep rare substance, ingredient, mineral, dye, chemical, plant, or tool names transliterated in parentheses alongside their English equivalent when known. "
        "Output ONLY the English translation, with no preamble."
    )
    text, model_used = router.chat_text(
        system_prompt=sys_prompt,
        user_prompt=f"{target_line}{script_note}Historical passage ({p['language_label']}):\n{arabic_text}",
        model=model,
        role="triage",
        provider=provider,
        temperature=0.15,
        max_tokens=800,
        disable_thinking=True,
        stream=True,
    )
    return {"english": text, "model_used": model_used, "hints_used": [], "disagreements": []}


def get_recipe_card_system_prompt(
    domain: str = "arabic_premodern",
    lens: str = "general_research",
) -> str:
    from rediscover.core.lenses import get_research_lens

    p = _domain_profile(domain)
    lens_cfg = get_research_lens(lens)
    return f"""You are a historian working with {p['role_desc']} (active lens: {lens_cfg['label']}).
Extract a clean, readable structured English Procedure / Protocol / Recipe Card from the provided {p['language_label']} passage — whether it is a medical remedy, culinary dish, chemical/alchemical synthesis, pigment/ink/craft formula, magical or liturgical ritual, festival/ceremony plan, civic/legal workflow, or mathematical/astronomical algorithm.
Keep rare/technical substance, reagent, ritual, institutional, or apparatus names transliterated alongside their English meaning.
Return ONLY valid JSON:
{{
  "title": "Short descriptive English title for this procedure, protocol, ritual, plan, or formula",
  "category": "medical_treatment | culinary_recipe | alchemical_procedure | ink_dye_pigment | metallurgy_craft | perfume_oil | agronomy_method | ritual_magic_protocol | civic_festival_protocol | legal_admin_protocol | astronomy_math_algorithm | engineering_construction | general_instruction",
  "preparation_type": "e.g. electuary | syrup | dish | alchemical_process | dye_pigment | metallurgy_alloy | ritual_invocation | amulet_talisman | festival_plan | civic_ordinance | legal_procedure | astronomical_algorithm | construction_method | other",
  "ingredients": [
    {{"name": "Ingredient, material, offering, provision, or required item (with transliteration if rare)", "dosage": "e.g., 3 drachms / 1 part / 20 torches / unspecified", "notes": "brief role, grade, or qualifier"}}
  ],
  "actors_and_roles": [
    {{"role": "officiant, practitioner, magistrate, guild, participants (omit or [] if not applicable)", "responsibilities": "what they do"}}
  ],
  "conditions_and_timing": "Timing, calendar date, lunar/astrological phase, purity state, temperature, or ''",
  "spoken_formulas_or_clauses": ["Any required incantation, prayer, oath, proclamation, or legal clause (or [])"],
  "method_steps": ["Step 1...", "Step 2..."],
  "ailments_treated": ["target purpose, ailment treated, ritual/civic outcome, or technical goal 1", "..."],
  "warnings_or_notes": "Any cautions, heat/timing/adulteration tests, taboos, penalties, or 'none'"
}}"""


RECIPE_CARD_SYSTEM_PROMPT = get_recipe_card_system_prompt("arabic_premodern")


def extract_recipe_card(
    router: LLMRouter,
    arabic_text: str,
    target_term: str | None = None,
    model: str | None = None,
    provider: str = "lemonade",
    domain: str = "arabic_premodern",
    lens: str = "general_research",
) -> dict[str, Any]:
    """Extract a structured English Protocol / Recipe Card from any historical passage."""
    p = _domain_profile(domain)
    hint = f"Focus term: {target_term}\n" if target_term else ""
    parsed, model_used = router.chat_json(
        system_prompt=get_recipe_card_system_prompt(domain, lens=lens),
        user_prompt=f"{hint}Extract a structured English Procedure / Protocol Card from this {p['language_label']} passage:\n\n{arabic_text}",
        model=model,
        role="dossier",
        provider=provider,
        temperature=0.1,
        max_tokens=1300,
    )
    return {
        "title": str(parsed.get("title") or "Historical Protocol"),
        "category": str(parsed.get("category") or "general_instruction"),
        "preparation_type": str(parsed.get("preparation_type") or "other"),
        "ingredients": parsed.get("ingredients") if isinstance(parsed.get("ingredients"), list) else [],
        "actors_and_roles": parsed.get("actors_and_roles") if isinstance(parsed.get("actors_and_roles"), list) else [],
        "conditions_and_timing": str(parsed.get("conditions_and_timing") or ""),
        "spoken_formulas_or_clauses": parsed.get("spoken_formulas_or_clauses") if isinstance(parsed.get("spoken_formulas_or_clauses"), list) else [],
        "method_steps": parsed.get("method_steps") if isinstance(parsed.get("method_steps"), list) else [],
        "ailments_treated": parsed.get("ailments_treated") if isinstance(parsed.get("ailments_treated"), list) else [],
        "warnings_or_notes": str(parsed.get("warnings_or_notes") or ""),
        "model_used": model_used,
    }
