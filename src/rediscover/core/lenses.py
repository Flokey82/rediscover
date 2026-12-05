"""Pluggable Research Lenses & General-Purpose Exploration Schema.

Generalizes Rediscover from a medicine-first explorer into a multi-domain historical
research workbench where medicine/pharmacology is one lens alongside chemistry/alchemy,
ritual/magic/liturgy, civic/festival administration, legal/diplomatic protocols,
crafts/cookery/agronomy, and open-ended general humanities research.

Built-in lenses can be extended with user-defined YAML or JSON files placed in
`data/lenses/*.yaml` or `data/lenses/*.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

# Canonical entity / rare-term categories usable across ALL research domains
TERM_CATEGORIES: tuple[dict[str, str], ...] = (
    {"id": "plant", "label": "Plant / Herb", "icon": "🌿", "group": "material"},
    {"id": "compound_drug", "label": "Compound Drug / Remedy", "icon": "🧪", "group": "medicine"},
    {"id": "mineral", "label": "Mineral / Stone", "icon": "🪨", "group": "material"},
    {"id": "chemical_reagent", "label": "Chemical / Reagent", "icon": "⚗️", "group": "chemistry"},
    {"id": "pigment_dye", "label": "Pigment / Ink / Dye", "icon": "🎨", "group": "craft"},
    {"id": "metal_alloy", "label": "Metal / Alloy", "icon": "⚒️", "group": "craft"},
    {"id": "food_dish", "label": "Food / Dish / Beverage", "icon": "🍲", "group": "culinary"},
    {"id": "tool_apparatus", "label": "Tool / Vessel / Apparatus", "icon": "🛠️", "group": "material"},
    {"id": "craft_process", "label": "Craft / Technical Process", "icon": "⚙️", "group": "craft"},
    {"id": "animal_product", "label": "Animal Product", "icon": "🐝", "group": "material"},
    {"id": "disease_symptom", "label": "Disease / Symptom", "icon": "🩺", "group": "medicine"},
    {"id": "anatomy", "label": "Anatomy", "icon": "🦴", "group": "medicine"},
    {"id": "ritual_action", "label": "Ritual / Liturgical Action", "icon": "🕯️", "group": "ritual"},
    {"id": "deity_spirit_invocation", "label": "Deity / Spirit / Invocation", "icon": "✨", "group": "ritual"},
    {"id": "civic_office_role", "label": "Office / Role / Title", "icon": "🏛️", "group": "civic"},
    {"id": "event_festival", "label": "Festival / Ceremony / Event", "icon": "🎭", "group": "civic"},
    {"id": "legal_instrument", "label": "Legal Clause / Instrument", "icon": "📜", "group": "legal"},
    {"id": "astronomical_calendar", "label": "Astronomy / Calendar / Time", "icon": "🌙", "group": "astronomy"},
    {"id": "architectural_structure", "label": "Architecture / Place Feature", "icon": "🏗️", "group": "engineering"},
    {"id": "person_source", "label": "Person / Authority / Source", "icon": "👤", "group": "entity"},
    {"id": "place", "label": "Place / Region", "icon": "🗺️", "group": "entity"},
    {"id": "measurement", "label": "Weight / Measure / Currency", "icon": "⚖️", "group": "entity"},
    {"id": "linguistic_or_ocr_noise", "label": "Linguistic / OCR Artifact", "icon": "⚠️", "group": "meta"},
    {"id": "other", "label": "Other", "icon": "🔖", "group": "meta"},
)
TERM_CATEGORY_MAP: dict[str, dict[str, str]] = {c["id"]: c for c in TERM_CATEGORIES}

# Built-in pluggable Research Lenses
BUILTIN_RESEARCH_LENSES: tuple[dict[str, Any], ...] = (
    {
        "id": "general_research",
        "label": "General Research (All Sources)",
        "short": "All Sources",
        "icon": "🌐",
        "color": "#58a6ff",
        "description": (
            "Domain-agnostic historical research across all source genres: technical recipes, "
            "chemistry/alchemy, rituals & liturgy, civic & festival planning, medicine, law, "
            "astronomy, engineering, and everyday correspondence."
        ),
        "role_focus": (
            "historical primary sources across disciplines (science, chemistry/alchemy, medicine, "
            "crafts, cookery, ritual & magical texts, civic/festival protocols, legal/diplomatic "
            "records, astronomy/calendars, and institutional administration)"
        ),
        "protocol_focus": (
            "EVERY actionable multi-step procedure, protocol, recipe, chemical/alchemical method, "
            "medical/clinical treatment, magical or liturgical ritual, festival/ceremony plan, "
            "civic/administrative procedure, legal/notarial workflow, astronomical/mathematical "
            "algorithm, or workshop/engineering instruction"
        ),
        "default_disciplines": [],
        "default_protocol_categories": [],
        "highlighted_term_categories": [
            "plant", "mineral", "chemical_reagent", "tool_apparatus", "ritual_action",
            "civic_office_role", "event_festival", "legal_instrument", "person_source", "place",
        ],
        "skeptic_profiles": ["philological", "procedural_feasibility", "evidence_grounding"],
    },
    {
        "id": "medicine_pharmacology",
        "label": "Medicine & Pharmacology",
        "short": "Medicine",
        "icon": "🧪",
        "color": "#58a6ff",
        "description": "Materia medica, compound drugs, prescriptions, clinical manuals, dietetics & toxicology.",
        "role_focus": "premodern medicine, pharmacology, botany, clinical therapeutics, and humoral dietetics",
        "protocol_focus": "medical remedies, compound drugs, surgical/clinical procedures, poultices, bloodletting, and therapeutic regimens",
        "default_disciplines": ["medicine", "agronomy_botany", "cooking"],
        "default_protocol_categories": ["medical_treatment", "perfume_oil", "culinary_recipe"],
        "highlighted_term_categories": [
            "plant", "compound_drug", "mineral", "animal_product", "disease_symptom", "anatomy", "measurement",
        ],
        "skeptic_profiles": ["philological", "botanical_medical", "evidence_grounding"],
    },
    {
        "id": "chemistry_alchemy",
        "label": "Chemistry, Alchemy & Materials",
        "short": "Chemistry/Alchemy",
        "icon": "⚗️",
        "color": "#bc8cff",
        "description": "Distillation, calcination, metallurgy, assaying, inks, pigments, dyes, glass & reagents.",
        "role_focus": "historical chemistry, alchemy, metallurgy, mineral assaying, pigments, inks, dyes, and workshop material science",
        "protocol_focus": "chemical syntheses, alchemical operations (calcination, sublimation, distillation, cupellation), ink/dye/pigment formulas, and metallurgical or glassmaking methods",
        "default_disciplines": ["alchemy_chemistry", "crafts_manufacturing", "engineering"],
        "default_protocol_categories": ["alchemical_procedure", "ink_dye_pigment", "metallurgy_craft", "engineering_construction"],
        "highlighted_term_categories": [
            "chemical_reagent", "mineral", "metal_alloy", "pigment_dye", "tool_apparatus", "craft_process",
        ],
        "skeptic_profiles": ["philological", "procedural_feasibility", "evidence_grounding"],
    },
    {
        "id": "ritual_magic_liturgy",
        "label": "Ritual, Magic & Liturgy",
        "short": "Ritual/Magic",
        "icon": "🕯️",
        "color": "#d2a8ff",
        "description": "Magical papyri, incantations, amulets, talismans, divination, purification rites & liturgical instructions.",
        "role_focus": "ancient and medieval ritual manuals, magical papyri, talismanic/astrological rites, liturgical rubrics, purification rituals, and sacred objects",
        "protocol_focus": "multi-step magical rituals, amulet/talisman fabrication, incantation or invocation rubrics, purification rites, divination procedures, and liturgical ceremonies (capturing timing, spoken formulas, consecrated objects, and participant roles)",
        "default_disciplines": ["ritual_magic_liturgy", "astronomy_calendar_math", "medicine"],
        "default_protocol_categories": ["ritual_magic_protocol", "astronomy_math_algorithm", "perfume_oil"],
        "highlighted_term_categories": [
            "ritual_action", "deity_spirit_invocation", "astronomical_calendar", "tool_apparatus", "plant", "mineral",
        ],
        "skeptic_profiles": ["philological", "institutional_ritual", "evidence_grounding"],
    },
    {
        "id": "civic_festival_admin",
        "label": "Festivals, Civic & Logistics",
        "short": "Civic/Festivals",
        "icon": "🏛️",
        "color": "#e3b341",
        "description": "Festival planning, processions, banquets, municipal ordinances, market regulation (Hisba), logistics & accounting.",
        "role_focus": "historical civic administration, festival & ceremonial organization, public banquets, guild/market regulation, supply logistics, and institutional planning",
        "protocol_focus": "multi-step festival and ceremony plans, civic/municipal ordinances, procession choreography, provisioning & banquet schedules, guild inspections, and administrative or logistical workflows (capturing officials, venues, calendar dates, supplies, and sequence of actions)",
        "default_disciplines": ["civic_festival_admin", "trade_guilds", "legal_diplomatic", "cooking"],
        "default_protocol_categories": ["civic_festival_protocol", "legal_admin_protocol", "culinary_recipe"],
        "highlighted_term_categories": [
            "event_festival", "civic_office_role", "legal_instrument", "astronomical_calendar", "measurement", "place", "food_dish",
        ],
        "skeptic_profiles": ["philological", "institutional_ritual", "evidence_grounding"],
    },
    {
        "id": "crafts_cookery_agronomy",
        "label": "Cookery, Agronomy & Crafts",
        "short": "Crafts/Cookery",
        "icon": "🍲",
        "color": "#f0883e",
        "description": "Cookbooks, fermentation, perfumery, agriculture, grafting, hydraulics, architecture & textile crafts.",
        "role_focus": "historical gastronomy, agronomy, botany, perfumery, textiles, architecture, and practical workshop crafts",
        "protocol_focus": "culinary recipes, fermentation and preservation methods, perfumery, agronomy/grafting schedules, textile dyeing, and architectural or hydraulic construction instructions",
        "default_disciplines": ["cooking", "agronomy_botany", "crafts_manufacturing", "engineering"],
        "default_protocol_categories": ["culinary_recipe", "agronomy_method", "perfume_oil", "ink_dye_pigment", "engineering_construction"],
        "highlighted_term_categories": [
            "food_dish", "plant", "pigment_dye", "tool_apparatus", "craft_process", "architectural_structure",
        ],
        "skeptic_profiles": ["philological", "procedural_feasibility", "evidence_grounding"],
    },
    {
        "id": "legal_diplomatic",
        "label": "Law, Charters & Diplomacy",
        "short": "Law/Charters",
        "icon": "📜",
        "color": "#79c0ff",
        "description": "Contracts, charters, wills, oaths, court procedures, petitions, tax rolls & notarial formularies.",
        "role_focus": "historical legal formularies, charters, contracts, notarial manuals, court procedures, oaths, petitions, and fiscal administration",
        "protocol_focus": "multi-step legal, judicial, diplomatic, or notarial procedures (witnessing, sealing, oath-taking, property transfer, petitioning, tax assessment, or arbitration workflows)",
        "default_disciplines": ["legal_diplomatic", "civic_festival_admin", "trade_guilds"],
        "default_protocol_categories": ["legal_admin_protocol", "civic_festival_protocol"],
        "highlighted_term_categories": [
            "legal_instrument", "civic_office_role", "person_source", "place", "measurement", "astronomical_calendar",
        ],
        "skeptic_profiles": ["philological", "institutional_ritual", "evidence_grounding"],
    },
)


def _load_custom_lenses(data_root: Path | None = None) -> list[dict[str, Any]]:
    """Optionally load user-authored YAML/JSON research lenses from `data/lenses/`."""
    root = (data_root or Path("data")) / "lenses"
    if not root.exists() or not root.is_dir():
        return []
    custom: list[dict[str, Any]] = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in {".yaml", ".yml", ".json"}:
            continue
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix.lower() != ".json" else json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        for it in items:
            if not isinstance(it, dict) or not it.get("id"):
                continue
            lid = str(it["id"]).strip()
            custom.append(
                {
                    "id": lid,
                    "label": str(it.get("label") or lid),
                    "short": str(it.get("short") or it.get("label") or lid),
                    "icon": str(it.get("icon") or "🔎"),
                    "color": str(it.get("color") or "#58a6ff"),
                    "description": str(it.get("description") or ""),
                    "role_focus": str(it.get("role_focus") or it.get("description") or "historical primary sources"),
                    "protocol_focus": str(it.get("protocol_focus") or "actionable multi-step instructions and procedures"),
                    "default_disciplines": list(it.get("default_disciplines") or []),
                    "default_protocol_categories": list(it.get("default_protocol_categories") or []),
                    "highlighted_term_categories": list(it.get("highlighted_term_categories") or []),
                    "skeptic_profiles": list(it.get("skeptic_profiles") or ["philological", "evidence_grounding"]),
                    "is_custom": True,
                }
            )
    return custom


def list_research_lenses(data_root: Path | None = None) -> list[dict[str, Any]]:
    """Return all built-in + user-defined research lenses."""
    by_id: dict[str, dict[str, Any]] = {d["id"]: dict(d) for d in BUILTIN_RESEARCH_LENSES}
    for c in _load_custom_lenses(data_root):
        by_id[c["id"]] = c
    return list(by_id.values())


def get_research_lens(lens_id: str | None = None, data_root: Path | None = None) -> dict[str, Any]:
    """Resolve a research lens by ID, falling back safely to `general_research`."""
    all_lenses = {l["id"]: l for l in list_research_lenses(data_root)}
    key = (lens_id or "general_research").strip().lower()
    return dict(all_lenses.get(key) or all_lenses["general_research"])


def list_term_categories() -> list[dict[str, str]]:
    return [dict(c) for c in TERM_CATEGORIES]


_SOURCE_TYPE_LABELS: dict[str, str] = {
    "openiti": "OpenITI Corpus",
    "cookbook_dietetics": "Cookbooks & Dietetics",
    "genizah_pgp": "Cairo Genizah (PGP)",
    "ocr": "OCR Manuscript Scans",
    "first1kgreek": "First1KGreek (TEI-XML)",
    "byzantine_greek": "Byzantine Greek",
    "papyrus_dclp": "Greco-Egyptian Papyri (DCLP)",
    "perseus_latin": "Classical & Medieval Latin",
    "gretil_sanskrit": "Sanskrit (GRETIL / DCS)",
    "demo_technical": "Early Modern Technical Demo",
    "custom": "Custom Collection",
}


def build_explorer_schema(
    store: Any,
    domain: str = "arabic_premodern",
    lens_id: str = "general_research",
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Build a data-driven UI schema for the active domain + research lens.

    Replaces hardcoded Arabic/medical HTML selects and presets with live metadata from the DB
    and active Research Lens.
    """
    from rediscover.core.disciplines import get_discipline_summary, list_disciplines
    from rediscover.core.procedures import PROCEDURE_CATEGORIES
    from rediscover.domains.custom_collection.config import load_collection_config

    custom_cfg = load_collection_config(domain, data_root=data_root or Path("data")) if domain.startswith("custom_") else None
    lens = get_research_lens(lens_id, data_root=data_root)
    all_lenses = list_research_lenses(data_root=data_root)

    # Discover actual datasets (source_type) present in this domain
    ds_rows = store.conn.execute(
        """
        SELECT source_type, COUNT(*) AS n_docs
        FROM documents
        WHERE domain = ?
        GROUP BY source_type
        ORDER BY n_docs DESC
        """,
        (domain,),
    ).fetchall()
    datasets = [
        {
            "id": str(r["source_type"]),
            "label": _SOURCE_TYPE_LABELS.get(str(r["source_type"]), str(r["source_type"]).replace("_", " ").title()),
            "documents": int(r["n_docs"]),
        }
        for r in ds_rows
        if r["source_type"]
    ]
    ds_ids = {d["id"] for d in datasets}

    # Domain- and lens-aware quick discovery presets
    presets: list[dict[str, str]] = [
        {"id": "unattested", "label": "★ Not in Dicts", "title": "Terms absent from loaded reference dictionaries"},
        {"id": "mysteries", "label": "🔍 Mysteries", "title": "Unidentified mysteries flagged by LLM analysis"},
    ]
    if "cookbook_dietetics" in ds_ids:
        presets.append({"id": "cookbooks", "label": "🍲 Cookbooks", "title": "Cookbooks & Dietetics crossover terms"})
    if "genizah_pgp" in ds_ids:
        presets.append({"id": "genizah", "label": "📜 Genizah", "title": "Cairo Genizah everyday fragments"})
    if "papyrus_dclp" in ds_ids:
        presets.append({"id": "papyri", "label": "🏺 Papyri", "title": "Greco-Egyptian documentary & literary papyri"})
    if "ocr" in ds_ids:
        presets.append({"id": "ocr", "label": "🖼️ OCR Crops", "title": "Handwritten manuscript OCR crops"})
    # Surface lens-specific discipline quick-filter pills when a specialized lens is chosen
    for disc_id in lens.get("default_disciplines") or []:
        if disc_id in {"ritual_magic_liturgy", "civic_festival_admin", "legal_diplomatic", "alchemy_chemistry"}:
            presets.append(
                {
                    "id": f"disc:{disc_id}",
                    "label": f"{lens['icon']} {disc_id.replace('_', ' ').title()}",
                    "title": f"Filter clusters appearing in {disc_id.replace('_', ' ')} sources",
                }
            )
            break
    presets.append({"id": "collections", "label": "⭐ Collections", "title": "Open saved Research Collections & Bookmarks"})

    # Put highlighted categories for this lens first while preserving every category
    hl = set(lens.get("highlighted_term_categories") or [])
    ordered_cats = sorted(
        list_term_categories(),
        key=lambda c: (0 if c["id"] in hl else 1, c["label"]),
    )

    return {
        "domain": domain,
        "custom_collection": custom_cfg.to_dict() if custom_cfg is not None else None,
        "active_lens": lens,
        "lenses": all_lenses,
        "disciplines": get_discipline_summary(store, domain=domain),
        "discipline_taxonomy": list_disciplines(),
        "protocol_categories": [dict(c) for c in PROCEDURE_CATEGORIES],
        "term_categories": ordered_cats,
        "datasets": datasets,
        "presets": presets,
    }
