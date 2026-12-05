"""Composable Research Playbooks, External Source Catalogs & Domain-Adaptable Skeptic Rubrics.

Powers Rediscover's Agentic Researcher 2.0 so users can steer investigations across ANY
historical source material — vocabulary mysteries, chemical/alchemical/medical recipes,
magical/liturgical rituals, festival/civic protocols, legal charters, or correspondence
social graphs — with custom research briefs and tailored adversarial Skeptic checklists.

User-defined extensions can be dropped into:
  - `data/playbooks/*.yaml` or `*.json`
  - `data/external_catalogs/*.yaml` or `*.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from rediscover.core.lenses import get_research_lens

# Built-in Research Playbooks (selectable in Mission Control UI & CLI)
BUILTIN_RESEARCH_PLAYBOOKS: tuple[dict[str, Any], ...] = (
    {
        "id": "mystery_lexicon",
        "label": "Unattested Lexicon & Loanword Hunt",
        "icon": "🔍",
        "default_lens": "general_research",
        "default_goal": (
            "Investigate top clean dictionary-unmatched terms in the active domain, rule out "
            "morphological, proper-name, or OCR false positives, inspect guild neighbors and "
            "explicit multilingual synonyms, and identify corroborating primary witnesses."
        ),
        "instructions": (
            "1. Start with `list_top_mysteries` or `find_corpus_gaps`.\n"
            "2. ALWAYS call `inspect_cluster(cluster_id=...)` AND `guild_neighbors(cluster_id=...)` before hypothesizing.\n"
            "3. Check `search_explicit_synonyms` and `compare_witnesses` to distinguish genuine rare terms or loanwords from scribal drift.\n"
            "4. Save every falsifiable lead with `record_hypothesis` citing exact doc_ids and witness snippets."
        ),
        "skeptic_profiles": ["philological", "botanical_medical", "evidence_grounding"],
    },
    {
        "id": "protocol_evolution",
        "label": "Multi-Step Protocol, Recipe & Ritual Evolution",
        "icon": "🧬",
        "default_lens": "general_research",
        "default_goal": (
            "Find and compare multi-step procedures or protocols across manuscripts (recipes, chemical "
            "syntheses, magical/liturgical rituals, festival/civic plans, or craft methods), extract "
            "structured steps/roles/materials, and trace how they mutate or substitute components across eras."
        ),
        "instructions": (
            "1. Start with `search_procedures` (by category, operation, or keyword) or `semantic_search` to locate procedural passages.\n"
            "2. Call `extract_protocol` on 2-3 key passages from distinct manuscripts/centuries to compare actors, timing, materials, and ordered steps.\n"
            "3. Use `guild_neighbors` and `search_corpus` to verify whether apparent substitutions (e.g. honey->sugar, lapis->indigo, altered ritual timing) are regional or chronological.\n"
            "4. Separate prescriptive/normative instructions from documented real-world execution."
        ),
        "skeptic_profiles": ["philological", "procedural_feasibility", "institutional_ritual", "evidence_grounding"],
    },
    {
        "id": "ritual_civic_inquiry",
        "label": "Ritual, Festival & Civic Protocol Audit",
        "icon": "🏛️",
        "default_lens": "civic_festival_admin",
        "default_goal": (
            "Investigate multi-step ritual, liturgical, festival, or civic-administrative protocols in the "
            "corpus: map required officials/roles, calendar/astrological timing, venues, provisions/offerings, "
            "and spoken formulas or legal clauses across independent witnesses."
        ),
        "instructions": (
            "1. Search with `semantic_search` and `search_procedures` for festival, procession, ritual, oath, or ordinance passages.\n"
            "2. Run `extract_protocol` with the appropriate lens (`ritual_magic_liturgy`, `civic_festival_admin`, or `legal_diplomatic`) to capture structured roles, timing, locations, and spoken clauses.\n"
            "3. Cross-check named officials or places with `query_social_graph` if correspondence data is available.\n"
            "4. Flag whether a witness describes a normative prescription or a dated historical performance."
        ),
        "skeptic_profiles": ["philological", "institutional_ritual", "evidence_grounding"],
    },
    {
        "id": "corpus_gap_hunter",
        "label": "Corpus Gaps & External Archive Planner",
        "icon": "🌉",
        "default_lens": "general_research",
        "default_goal": (
            "Use `find_corpus_gaps` and `query_external_catalogs` to identify missing temporal, regional, "
            "or practice-vs-treatise bridges, verify them against live corpus witnesses, and propose "
            "high-signal open primary sources or IIIF manuscripts to ingest next."
        ),
        "instructions": (
            "1. Run `find_corpus_gaps` first, then inspect at least 2 concrete `cluster_id` witnesses with `inspect_cluster`.\n"
            "2. Call `query_external_catalogs` and (where relevant) `search_wellcome_iiif` or `search_untranscribed_pgp`.\n"
            "3. Rank concrete open-access sources by how many live corpus gaps they close."
        ),
        "skeptic_profiles": ["philological", "evidence_grounding"],
    },
    {
        "id": "hypothesis_verification",
        "label": "Adversarial Hypothesis Re-Testing",
        "icon": "🧪",
        "default_lens": "general_research",
        "default_goal": (
            "Review open hypotheses in hypothesis memory (`list_hypotheses`), test each against current "
            "witnesses, explicit synonyms, guild neighbors, and extracted protocols, and either strengthen "
            "or rigorously refute them."
        ),
        "instructions": (
            "1. Call `list_hypotheses` to pull open or needs_expert hypotheses.\n"
            "2. Re-inspect primary passages (`inspect_cluster`, `compare_witnesses`, `search_corpus`) looking specifically for counter-evidence.\n"
            "3. Update each tested hypothesis via `record_hypothesis` using its existing `hyp_id`."
        ),
        "skeptic_profiles": ["philological", "procedural_feasibility", "evidence_grounding"],
    },
    {
        "id": "social_institution_audit",
        "label": "Actors, Correspondence & Institutional Network",
        "icon": "✉️",
        "default_lens": "civic_festival_admin",
        "default_goal": (
            "Cross-reference correspondence actors, officials, merchants, or cited authorities in "
            "`query_social_graph` with primary-source passages and procedural texts to uncover social "
            "ties, institutional roles, disputes, and transmission circles."
        ),
        "instructions": (
            "1. Query `query_social_graph` for active actors, topics, or gossip/disputes.\n"
            "2. Cross-reference key places, commodities, offices, or cited authorities against the main corpus via `semantic_search` and `search_corpus`.\n"
            "3. Carefully guard against homonymous name conflation across different centuries or cities."
        ),
        "skeptic_profiles": ["philological", "institutional_ritual", "evidence_grounding"],
    },
    {
        "id": "custom_brief",
        "label": "Custom Research Brief (Free-Form)",
        "icon": "📝",
        "default_lens": "general_research",
        "default_goal": "Follow the user's custom research brief strictly using available corpus, protocol, social, and archival tools.",
        "instructions": (
            "Follow the user's custom research instructions closely while maintaining strict witness grounding:\n"
            "1. Use `semantic_search`, `search_procedures`, `inspect_cluster`, `extract_protocol`, and `query_social_graph` as needed.\n"
            "2. Cite exact `doc_id`s and observed snippets for every factual claim.\n"
            "3. Clearly separate Primary Witness Evidence from Working Hypotheses."
        ),
        "skeptic_profiles": ["philological", "procedural_feasibility", "institutional_ritual", "evidence_grounding"],
    },
)

# Composable Adversarial Skeptic Checklists
SKEPTIC_RUBRICS: dict[str, dict[str, Any]] = {
    "philological": {
        "label": "Philological & Orthographic Rigor",
        "checks": [
            ("morphology", "MORPHOLOGICAL / GRAMMATICAL ILLUSION: Is the 'mystery' actually an ordinary inflected form, clitic-attached word, verbal noun, or plural?"),
            ("proper_name", "PROPER NAME / CODE-SWITCHING: Is it an author/official name, gentilic/place adjective, or cross-script code-switch rather than a technical term?"),
            ("ocr_tashif", "OCR TYPO / SCRIBAL DRIFT: Could it be an upstream OCR error or single-stroke/dot copyist slip of a common word?"),
            ("chronology", "CHRONOLOGICAL ANACHRONISM: Does it confuse author death/floruit date with physical manuscript copy date, or claim 'first mention ever' instead of 'earliest witness in this corpus'?"),
        ],
    },
    "botanical_medical": {
        "label": "Botanical, Taxonomic & Medical Caution",
        "checks": [
            ("botanical", "BOTANICAL / TAXONOMIC CONFLATION: Does the draft conflate distinct species/products (e.g. Nigella vs Cuminum, pitch vs pine nut) or overconfidently assert a single modern Linnaean binomial?"),
        ],
    },
    "procedural_feasibility": {
        "label": "Material, Chemical & Procedural Feasibility",
        "checks": [
            ("procedural_feasibility", "PRACTICAL / CHEMICAL / PROCEDURAL PLAUSIBILITY: Does the draft hallucinate steps, quantities, reagents, or apparatus not stated in the witness, or confuse a theoretical/allegorical passage with an actionable lab/workshop procedure?"),
        ],
    },
    "institutional_ritual": {
        "label": "Ritual, Civic & Institutional Distinction",
        "checks": [
            ("prescriptive_vs_descriptive", "NORMATIVE PRESCRIPTION vs. HISTORICAL EXECUTION: Does the draft assume a ritual manual, festival ordinance, or legal formulary was actually enacted as written without independent documentary evidence?"),
            ("role_conflation", "OFFICE / ROLE / IDENTITY CONFLATION: Does it conflate homonymous individuals, distinct civic offices, or regional festivals from different centuries?"),
        ],
    },
    "evidence_grounding": {
        "label": "Zero-Hallucination Tool-Trace Grounding",
        "checks": [
            ("evidence_grounding", "UNSUPPORTED / HALLUCINATED CITATION: Does any claim in `primary_evidence` or `working_hypotheses` go beyond what was ACTUALLY returned in the Tool Trace?"),
        ],
    },
}

# Externalized Open-Access Archival Source Catalog (Medical + General Humanities, Chemistry, Ritual, Civic & Legal)
DEFAULT_EXTERNAL_SOURCE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "id": "byzantine_cmg_oribasius_paul",
        "gap_types": ["late_antique_bridge", "greek_to_arabic", "medical_encyclopedia"],
        "disciplines": ["medicine"],
        "era_ce": "360–680 CE",
        "title": "Byzantine Medical Encyclopedists (Oribasius, Aetius of Amida, Paul of Aegina, Alexander of Tralles)",
        "source": "CMG / First1KGreek / Open Greek & Latin",
        "access": "Open TEI-XML / Public Domain",
        "url": "https://cmg.bbaw.de/epubl/online/editionen.html",
        "why_it_fills_gap": "Closes the 4th–7th c. CE transmission gap between Galen/Dioscorides and Syriac/Abbasid Arabic translations.",
    },
    {
        "id": "papyri_dclp_medical",
        "gap_types": ["late_antique_bridge", "everyday_practice", "greek_to_arabic"],
        "disciplines": ["medicine", "ritual_magic_liturgy", "civic_festival_admin"],
        "era_ce": "1st–8th c. CE",
        "title": "Papyri.info DCLP / DDbDP Greco-Egyptian Documentary & Literary Papyri",
        "source": "papyri/idp.data (GitHub EpiDoc TEI-XML, CC-BY)",
        "access": "Open GitHub TEI-XML",
        "url": "https://github.com/papyri/idp.data",
        "why_it_fills_gap": "Everyday Greco-Egyptian prescriptions, druggist lists, festival accounts, contracts, and administrative petitions.",
    },
    {
        "id": "pgm_greek_magical_papyri",
        "gap_types": ["ritual_protocol", "everyday_practice", "late_antique_bridge"],
        "disciplines": ["ritual_magic_liturgy", "medicine", "alchemy_chemistry"],
        "era_ce": "2nd c. BCE – 5th c. CE",
        "title": "Papyri Graecae Magicae (PGM) & Demotic Magical Papyri (DCLP / Trismegistos)",
        "source": "papyri/idp.data (DCLP Magical) / Trismegistos",
        "access": "Open EpiDoc TEI-XML / Metadata",
        "url": "https://papyri.info/",
        "why_it_fills_gap": "Primary multi-step ritual manuals combining ink recipes, botanical fumigations, astrological timing, and spoken invocations.",
    },
    {
        "id": "phi_epigraphic_civic_festivals",
        "gap_types": ["civic_festival_protocol", "legal_diplomatic", "institutional_bridge"],
        "disciplines": ["civic_festival_admin", "legal_diplomatic", "ritual_magic_liturgy"],
        "era_ce": "5th c. BCE – 4th c. CE",
        "title": "Greek & Latin Civic Decrees, Sacred Laws & Festival Ordinances (CGRN / PHI / EDCS)",
        "source": "Collection of Greek Ritual Norms (CGRN) / Open Epigraphy",
        "access": "Open CC-BY XML / Web",
        "url": "https://cgrn.ulg.ac.be/",
        "why_it_fills_gap": "Multi-step festival schedules, sacrificial/banquet provisions, procession routes, civic magistrate roles, and penalties.",
    },
    {
        "id": "monasterium_medieval_charters",
        "gap_types": ["legal_diplomatic", "civic_festival_protocol", "latin_bridge"],
        "disciplines": ["legal_diplomatic", "civic_festival_admin", "trade_guilds"],
        "era_ce": "8th–18th c. CE",
        "title": "Monasterium.net / CEI European Medieval & Early Modern Charters",
        "source": "ICARUS Monasterium Open Charter Archive",
        "access": "Open CEI-XML / IIIF",
        "url": "https://www.monasterium.net/",
        "why_it_fills_gap": "Massive open corpus of charters, guild statutes, municipal ordinances, property contracts, and witnessing protocols.",
    },
    {
        "id": "alchemical_recipes_chymistry",
        "gap_types": ["alchemy_chemistry", "craft_protocol", "latin_bridge"],
        "disciplines": ["alchemy_chemistry", "crafts_manufacturing"],
        "era_ce": "3rd–17th c. CE",
        "title": "Chymistry of Isaac Newton / Greek & Arabic Alchemical Corpora (Zosimos, Jabir, Mappae Clavicula)",
        "source": "Indiana Chymistry TEI / OpenITI / First1KGreek",
        "access": "Open TEI-XML / Public Domain",
        "url": "https://webapp1.dlib.indiana.edu/newton/",
        "why_it_fills_gap": "Detailed multi-step laboratory operations (calcination, sublimation, cupellation, pigment synthesis) and apparatus nomenclature.",
    },
    {
        "id": "syriac_book_of_medicines",
        "gap_types": ["late_antique_bridge", "greek_to_arabic", "syriac_bridge"],
        "disciplines": ["medicine", "astronomy_calendar_math"],
        "era_ce": "5th–9th c. CE",
        "title": "The Syriac Book of Medicines (ed. E. A. Wallis Budge) + Digital Syriac Corpus",
        "source": "Public Domain / srophe/syriac-corpus",
        "access": "Open Text / TEI-XML",
        "url": "https://github.com/srophe/syriac-corpus",
        "why_it_fills_gap": "Primary Syriac pharmacological, anatomical, and astrological/omen witness bridging Greek and Abbasid Arabic.",
    },
    {
        "id": "qdl_bl_baghdadi_cookbook",
        "gap_types": ["cookbook_bridge", "everyday_practice", "culinary_medicine"],
        "disciplines": ["cooking", "medicine"],
        "era_ce": "1226 CE",
        "title": "al-Baghdadi — Kitab al-Tabikh (British Library / QDL Or 5099)",
        "source": "Qatar Digital Library / British Library Open IIIF",
        "access": "Open IIIF (Kraken Muharaf ready)",
        "url": "https://www.qdl.qa/en/archive/81055/vdc_100000000041.0x00037c",
        "why_it_fills_gap": "Classic Abbasid Baghdad culinary treatise absent from OpenITI; tests food-vs-medicine ingredient crossovers.",
    },
    {
        "id": "qdl_bl_ibn_adim_wusla",
        "gap_types": ["cookbook_bridge", "everyday_practice", "culinary_medicine"],
        "disciplines": ["cooking", "crafts_manufacturing"],
        "era_ce": "13th c. CE",
        "title": "Ibn al-Adim — al-Wusla ila al-Habib (British Library / QDL Add MS 23419, ff. 234r–280r)",
        "source": "Qatar Digital Library / British Library Open IIIF",
        "access": "Open IIIF (Kraken Muharaf ready)",
        "url": "https://www.qdl.qa/",
        "why_it_fills_gap": "Ayyubid Aleppo cookbook rich in Levantine aromatics, perfumes, electuaries, and syrups.",
    },
    {
        "id": "qdl_bl_ibn_razin_fadalat",
        "gap_types": ["cookbook_bridge", "maghrib_andalus", "everyday_practice"],
        "disciplines": ["cooking", "agronomy_botany"],
        "era_ce": "13th c. CE",
        "title": "Ibn Razin al-Tujibi — Fadalat al-Khiwan (British Library / QDL Or 5927, ff. 101r–204v)",
        "source": "Qatar Digital Library / British Library Open IIIF",
        "access": "Open IIIF",
        "url": "https://www.qdl.qa/",
        "why_it_fills_gap": "Andalusi-Maghrebi cookbook rich in Western Mediterranean, Romance ('ajamiyya), and Amazigh (Berber) vocabulary.",
    },
    {
        "id": "cambridge_curious_cures_latin",
        "gap_types": ["latin_bridge", "everyday_practice", "medieval_receptaria"],
        "disciplines": ["medicine", "ritual_magic_liturgy"],
        "era_ce": "8th–14th c. CE",
        "title": "Cambridge Curious Cures & St. Gallen Early Medieval Latin Receptaria",
        "source": "Cambridge CUDL & e-codices Open IIIF",
        "access": "Open IIIF",
        "url": "https://cudl.lib.cam.ac.uk/collections/curiouscures/1",
        "why_it_fills_gap": "8,000+ everyday monastic & lay Latin remedies, charms, and craft notes bridging Late Antiquity and medieval Europe.",
    },
    {
        "id": "persian_kitab_al_abniya",
        "gap_types": ["persian_corridor", "unattested_loanword", "eastern_trade"],
        "disciplines": ["medicine", "alchemy_chemistry"],
        "era_ce": "975–1136 CE",
        "title": "Abu Mansur Muwaffaq's Kitab al-Abniya & al-Jurjani's Zakhira-yi Khwarazmshahi",
        "source": "OpenITI Persian / Wellcome Persian IIIF",
        "access": "Open Text / Open IIIF",
        "url": "https://wellcomecollection.org/works?query=Zakhira+Persian",
        "why_it_fills_gap": "Explains Indo-Persian and Sanskrit-origin substance and technical terms unmatched in Classical Arabic dictionaries.",
    },
    {
        "id": "maimonides_drug_glossary",
        "gap_types": ["multilingual_synonym", "maghrib_andalus", "greek_to_arabic"],
        "disciplines": ["medicine", "agronomy_botany"],
        "era_ce": "12th c. CE",
        "title": "Maimonides — Sharh Asma' al-'Uqqar (Glossary of Drug Names, 405 entries)",
        "source": "Sefaria / Open Editions / Ktiv IIIF",
        "access": "Scholarly Gold-Standard Reference",
        "url": "https://www.sefaria.org/",
        "why_it_fills_gap": "Explicit multilingual synonym key mapping Arabic, Greek, Syriac, Persian, Amazigh/Berber, and Andalusi Romance names.",
    },
)


def _load_user_yaml_or_json(folder: Path) -> list[dict[str, Any]]:
    if not folder.exists() or not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in {".yaml", ".yml", ".json"}:
            continue
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix.lower() != ".json" else json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, list):
            out.extend([x for x in raw if isinstance(x, dict)])
        elif isinstance(raw, dict):
            out.append(raw)
    return out


def list_research_playbooks(data_root: Path | None = None) -> list[dict[str, Any]]:
    """Return built-in + user-authored research playbooks (`data/playbooks/*.yaml|*.json`)."""
    by_id: dict[str, dict[str, Any]] = {p["id"]: dict(p) for p in BUILTIN_RESEARCH_PLAYBOOKS}
    for item in _load_user_yaml_or_json((data_root or Path("data")) / "playbooks"):
        pid = str(item.get("id") or "").strip()
        if not pid:
            continue
        by_id[pid] = {
            "id": pid,
            "label": str(item.get("label") or pid),
            "icon": str(item.get("icon") or "🧭"),
            "default_lens": str(item.get("default_lens") or "general_research"),
            "default_goal": str(item.get("default_goal") or ""),
            "instructions": str(item.get("instructions") or ""),
            "skeptic_profiles": list(item.get("skeptic_profiles") or ["philological", "evidence_grounding"]),
            "is_custom": True,
        }
    return list(by_id.values())


def get_research_playbook(playbook_id: str | None = None, data_root: Path | None = None) -> dict[str, Any]:
    all_pb = {p["id"]: p for p in list_research_playbooks(data_root)}
    key = (playbook_id or "mystery_lexicon").strip().lower()
    return dict(all_pb.get(key) or all_pb["mystery_lexicon"])


def list_external_source_catalog(data_root: Path | None = None) -> list[dict[str, Any]]:
    """Return built-in + user-extensible external primary-source catalog entries."""
    by_id: dict[str, dict[str, Any]] = {c["id"]: dict(c) for c in DEFAULT_EXTERNAL_SOURCE_CATALOG}
    for item in _load_user_yaml_or_json((data_root or Path("data")) / "external_catalogs"):
        cid = str(item.get("id") or "").strip()
        if not cid:
            continue
        by_id[cid] = {
            "id": cid,
            "gap_types": list(item.get("gap_types") or ["custom"]),
            "disciplines": list(item.get("disciplines") or ["general_humanities"]),
            "era_ce": str(item.get("era_ce") or "unspecified"),
            "title": str(item.get("title") or cid),
            "source": str(item.get("source") or "External Catalog"),
            "access": str(item.get("access") or "Open Access"),
            "url": str(item.get("url") or ""),
            "why_it_fills_gap": str(item.get("why_it_fills_gap") or ""),
            "is_custom": True,
        }
    return list(by_id.values())


def build_agent_system_prompt(
    playbook_id: str = "mystery_lexicon",
    lens_id: str = "general_research",
    custom_instructions: str = "",
    data_root: Path | None = None,
) -> str:
    """Assemble the Scientist Agent system prompt from playbook + research lens + user brief."""
    pb = get_research_playbook(playbook_id, data_root=data_root)
    lens = get_research_lens(lens_id or pb.get("default_lens"), data_root=data_root)
    extra_block = (
        f"\nUSER CUSTOM RESEARCH INSTRUCTIONS (FOLLOW CLOSELY):\n{custom_instructions.strip()}\n"
        if (custom_instructions or "").strip()
        else ""
    )
    return f"""You are Rediscover's Autonomous Historical Research Agent (Scientist Role).
Active Research Lens: {lens['label']} — {lens['role_focus']}.
Active Playbook: {pb['label']} (`{pb['id']}`).

PLAYBOOK STRATEGY:
{pb['instructions']}
{extra_block}
SCIENTIFIC RIGOR RULES:
1. NEVER claim a word is "unattested" if it is an ordinary inflected form, verbal noun, well-known loanword, proper name, code-switch, or OCR typo — explicitly diagnose and rule out false positives!
2. MANDATORY: Whenever `find_corpus_gaps` or `list_top_mysteries` gives you a `cluster_id`, ALWAYS call `inspect_cluster(cluster_id=...)` to read the ACTUAL primary-source passages before forming any hypothesis! NEVER guess meaning from transliteration alone!
3. Ground EVERY claim in exact witness doc_ids, passage snippets, extracted protocol fields, or verbatim quotes observed from tools.
4. Distinguish author death/floruit dates from manuscript copy dates, distinguish normative/prescriptive instructions (rituals, ordinances, recipes) from documented historical execution, and treat modern identifications as proposed/conventional.
5. Check existing `research_hypotheses` memory so you can verify or refute open leads rather than repeating work.
6. Note that a dedicated SKEPTIC agent will adversarially audit your final report against your FULL raw tool observations — do not exaggerate or invent evidence!

At each step, respond with ONLY a single JSON object choosing ONE tool action:
{{
  "thought": "concise reasoning about what you observed and what question to test next",
  "tool": "one of: list_top_mysteries | inspect_cluster | guild_neighbors | compare_witnesses | search_corpus | semantic_search | search_procedures | extract_protocol | query_social_graph | search_explicit_synonyms | find_corpus_gaps | query_external_catalogs | list_hypotheses | record_hypothesis | search_wellcome_iiif | search_untranscribed_pgp | fetch_and_ocr_iiif | finish_report",
  "args": {{ ... tool-specific arguments ... }}
}}

Tool signatures:
- list_top_mysteries: {{"domain": "arabic_premodern|greek_ancient|latin_medieval|sanskrit_ayurveda|historical_technical", "dict_status": "unattested|unrecorded_variant|dozy_only", "limit": 10}}
- inspect_cluster: {{"cluster_id": 12345}}
- guild_neighbors: {{"cluster_id": 12345, "limit": 12}} (co-occurring rare terms in the same passages/protocols)
- compare_witnesses: {{"cluster_id": 12345}}
- search_corpus: {{"query": "SINGLE word in NATIVE script (e.g. Arabic 'قلقند', Greek 'αψινθιον', Latin 'absinthium')", "domain": "...", "limit": 8}}
- semantic_search: {{"query": "Plain-English concept or topic (e.g. 'blue pigment indigo', 'festival procession', 'purification ritual')", "domain": "...", "limit": 8}}
- search_procedures: {{"domain": "...", "category": "optional e.g. alchemical_procedure|ritual_magic_protocol|civic_festival_protocol|medical_treatment|culinary_recipe|...", "query": "optional keyword", "limit": 10}}
- extract_protocol: {{"doc_id": "...", "seq_idx": 0, "domain": "...", "lens": "{lens['id']}"}} (extract structured steps, actors, timing, materials & spoken clauses from a passage)
- query_social_graph: {{"query": "optional person/topic/place keyword", "kind": "actors|letters|opinions", "limit": 10}} (searches Rediscover Social correspondence & signed interactions if available)
- search_explicit_synonyms: {{"domain": "...", "language": "Persian|Greek|Amazigh (Berber)|Syriac|...", "limit": 15}}
- find_corpus_gaps: {{"domain": "...", "limit": 10}}
- query_external_catalogs: {{"gap_type": "late_antique_bridge|ritual_protocol|civic_festival_protocol|legal_diplomatic|alchemy_chemistry|everyday_practice|cookbook_bridge|latin_bridge|persian_corridor|unattested_loanword", "query": "optional English keyword"}}
- list_hypotheses: {{"domain": "...", "status": "open|supported|refuted|needs_expert", "limit": 15}}
- record_hypothesis: {{"hyp_id": "optional_existing_id", "title": "short hypothesis title", "claim": "testable claim", "status": "open|supported|refuted|needs_expert", "variant_key": "", "canonical_form": "", "romanized": "", "evidence": ["doc_id: quote"]}}
- search_wellcome_iiif: {{"query": "English or Latin catalog keyword", "language": "ara|per|lat|heb|eng", "limit": 8}}
- search_untranscribed_pgp: {{"deck": "medical_untrans|alchemy_chemistry|cooking_food|unclassified|arabic_script", "search": "ENGLISH catalog keyword only", "limit": 8}}
- fetch_and_ocr_iiif: {{"manifest_url": "https://...", "doc_id": "safe_id", "max_pages": 1, "script": "arabic|hebrew|latin|greek"}}
- finish_report: {{
    "title": "Concise research question / discovery title",
    "verdict": "genuine_lead | false_positive_ruled_out | archival_source_lead | cross_cultural_link | protocol_evolution_finding | corpus_gap_plan",
    "primary_term": {{"variant_key": "", "canonical_form": "", "romanized": ""}},
    "executive_summary": "2-4 sentence sober, evidence-grounded summary",
    "primary_evidence": ["bullet 1 citing exact doc_id + verbatim quote", "..."],
    "working_hypotheses": ["bullet 1 clearly marked as hypothesis", "..."],
    "recommended_sources_to_pull": [{{"title": "...", "manifest_url": "...", "rationale": "..."}}],
    "open_questions_for_domain_expert": ["question 1 for a specialist historian/philologist", "..."]
  }}"""


def build_skeptic_system_prompt(
    playbook_id: str = "mystery_lexicon",
    lens_id: str = "general_research",
    data_root: Path | None = None,
) -> str:
    """Assemble a domain- and playbook-aware adversarial Skeptic rubric."""
    pb = get_research_playbook(playbook_id, data_root=data_root)
    lens = get_research_lens(lens_id or pb.get("default_lens"), data_root=data_root)

    profile_ids: list[str] = []
    for pid in list(pb.get("skeptic_profiles") or []) + list(lens.get("skeptic_profiles") or []):
        if pid in SKEPTIC_RUBRICS and pid not in profile_ids:
            profile_ids.append(pid)
    if "evidence_grounding" not in profile_ids:
        profile_ids.append("evidence_grounding")

    checks: list[tuple[str, str]] = []
    seen_codes: set[str] = set()
    for pid in profile_ids:
        for code, desc in SKEPTIC_RUBRICS[pid]["checks"]:
            if code not in seen_codes:
                seen_codes.add(code)
                checks.append((code, desc))

    numbered = "\n".join(f"{i}. {desc}" for i, (_, desc) in enumerate(checks, start=1))
    check_enum = "|".join(code for code, _ in checks)

    return f"""You are the ADVERSARIAL SKEPTIC REVIEWER for Rediscover (active lens: {lens['label']}, playbook: {pb['label']}).
Your ONLY job is to stress-test and try to DEBUNK the Scientist Agent's draft report against the actual raw tool observations, protecting the project from overclaiming, anachronism, or hallucination across any historical domain.

Check ALL {len(checks)} failure modes ruthlessly:
{numbered}

Return ONLY a valid JSON object:
{{
  "overall_verdict": "survived | downgraded | debunked",
  "recommended_hypothesis_status": "supported | open | needs_expert | refuted",
  "summary": "2-3 sentence candid peer-review verdict explaining why the lead survived, was downgraded, or was debunked.",
  "challenges": [
    {{"check": "{check_enum}", "severity": "low|medium|high", "detail": "specific critique"}}
  ],
  "surviving_leads": ["specific claim that genuinely holds up under scrutiny"],
  "debunked_claims": ["specific claim that should be dropped or qualified"]
}}"""
