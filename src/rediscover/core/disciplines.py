"""Unified Multi-Discipline / Sub-Category Taxonomy & Cross-Category Bridge Engine.

Organizes historical technical & procedural texts (medicine, cooking, alchemy/chemistry,
crafts/manufacturing/pigments/metals, agronomy/botany/perfumery, engineering, trade/guilds)
into one cohesive cross-linkable network with discipline filtering and cross-category analysis.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

DISCIPLINES: tuple[dict[str, str], ...] = (
    {
        "id": "medicine",
        "label": "Medicine & Pharmacology",
        "short": "Medicine",
        "icon": "🧪",
        "color": "#58a6ff",
        "description": "Materia medica, compound drugs, prescriptions, clinical manuals & toxicology.",
    },
    {
        "id": "cooking",
        "label": "Cooking & Dietetics",
        "short": "Cooking",
        "icon": "🍲",
        "color": "#f0883e",
        "description": "Cookbooks, fermentation, beverages, sweetmeats, food preservation & humoral dietetics.",
    },
    {
        "id": "alchemy_chemistry",
        "label": "Alchemy & Chemistry",
        "short": "Alchemy/Chem",
        "icon": "⚗️",
        "color": "#bc8cff",
        "description": "Distillation, calcination, salts, vitriols, elixirs, reagents & chemical properties.",
    },
    {
        "id": "crafts_manufacturing",
        "label": "Crafts, Metals, Pigments & Textiles",
        "short": "Crafts/Metals",
        "icon": "🎨",
        "color": "#39c5cf",
        "description": "Metallurgy, crucible steel, inks, paper, pigments, dyes, glass, gems & assaying.",
    },
    {
        "id": "agronomy_botany",
        "label": "Agronomy, Botany & Perfumery",
        "short": "Agronomy/Botany",
        "icon": "🌾",
        "color": "#3fb950",
        "description": "Farming, grafting, herbals, botanical taxonomies, aromatics & perfume distillation.",
    },
    {
        "id": "engineering",
        "label": "Engineering & Architecture",
        "short": "Engineering",
        "icon": "⚙️",
        "color": "#ff7b72",
        "description": "Hydraulics, automata, mortars/concrete, surveying, machines & construction crafts.",
    },
    {
        "id": "trade_guilds",
        "label": "Trade, Guilds & Hisba",
        "short": "Trade/Guilds",
        "icon": "⚖️",
        "color": "#e3b341",
        "description": "Market-inspector (Hisba) guild handbooks, spice-trade letters, adulteration tests & inventories.",
    },
    {
        "id": "ritual_magic_liturgy",
        "label": "Ritual, Magic & Liturgy",
        "short": "Ritual/Magic",
        "icon": "🕯️",
        "color": "#d2a8ff",
        "description": "Magical papyri, incantations, talismans, amulets, divination, purification rites & liturgical rubrics.",
    },
    {
        "id": "civic_festival_admin",
        "label": "Festivals, Civic & Logistics",
        "short": "Civic/Festivals",
        "icon": "🏛️",
        "color": "#ffa657",
        "description": "Festival planning, processions, banquets, municipal ordinances, logistics, household & ceremonial manuals.",
    },
    {
        "id": "legal_diplomatic",
        "label": "Law, Charters & Diplomacy",
        "short": "Law/Charters",
        "icon": "📜",
        "color": "#79c0ff",
        "description": "Contracts, charters, court procedures, oaths, wills, petitions, fiscal & notarial formularies.",
    },
    {
        "id": "astronomy_calendar_math",
        "label": "Astronomy, Calendars & Math",
        "short": "Astronomy/Math",
        "icon": "🌙",
        "color": "#a5d6ff",
        "description": "Zij tables, calendars, timekeeping, astrolabes, computational algorithms & celestial omens.",
    },
    {
        "id": "general_humanities",
        "label": "General / Miscellaneous Sources",
        "short": "General",
        "icon": "📚",
        "color": "#8b949e",
        "description": "Historical chronicles, correspondence, travelogues, encyclopedias & multi-topic source material.",
    },
)

DISCIPLINE_MAP: dict[str, dict[str, str]] = {d["id"]: d for d in DISCIPLINES}

# Exact URI / doc_id prefix overrides for iconic multi-discipline works
_EXPLICIT_OVERRIDES: tuple[tuple[str, str], ...] = (
    # Arabic Alchemy & Chemistry
    ("0753CizzDinJaldaki.DurratGhawwas", "alchemy_chemistry"),
    ("0200YahyaIbnBitriq.SirrAsrar", "alchemy_chemistry"),
    ("0949MuhammadIbnYusufHarawi.BahrJawahir", "alchemy_chemistry"),
    ("0682ZakariyaQazwini.CajaibMakhluqat", "alchemy_chemistry"),
    # Arabic Crafts, Metallurgy, Gems, Inks & Paper
    ("0440AbuRayhanBiruni.Jamahir", "crafts_manufacturing"),
    ("0454IbnBadisSanhaji.CumdatKuttab", "crafts_manufacturing"),
    ("0749IbnAkfaniSinjari.NukhabDhakhair", "crafts_manufacturing"),
    ("0727ShamsDinDimashqi.NukhbatDahr", "crafts_manufacturing"),
    # Arabic Trade, Guilds & Hisba Market Manuals
    ("0550SaqatiMaliqi.AdabHisba", "trade_guilds"),
    ("0590IbnNasrJalalDinShayzari.NihayatRutba", "trade_guilds"),
    ("0626IbnBassamMuhtasib.NihayatRutba", "trade_guilds"),
    ("0729IbnUkhuwwa.MacalimQurba", "trade_guilds"),
    ("0728IbnTaymiyya.Hisba", "trade_guilds"),
    ("0909IbnMabrid.Hisba", "trade_guilds"),
    ("0944IbnDaybac.BughratIrba", "trade_guilds"),
    # Arabic Agronomy, Botany & Natural History
    ("0499IbnBassal.Filaha", "agronomy_botany"),
    ("0580IbnCawwam.Filaha", "agronomy_botany"),
    ("0370CaribQurtubi.TartibAnwa", "agronomy_botany"),
    ("1127KhayrDinIbnIlyas.FalahFallah", "agronomy_botany"),
    ("0298IshaqIbnHunayn.TafsirNiqulawusFiNabat", "agronomy_botany"),
    ("0852SirajDinIbnWardi.CajaibNabatat", "agronomy_botany"),
    # Greek Mineralogy, Botany, Perfumes & Engineering
    ("0287BCETheophrastus.DeLapidibus", "crafts_manufacturing"),
    ("0287BCETheophrastus.DeOdoribus", "agronomy_botany"),
    ("0287BCETheophrastus.HistoriaPlantarum", "agronomy_botany"),
    ("0287BCETheophrastus.DeCausisPlantarum", "agronomy_botany"),
    ("0060HeroAlexandrinus.", "engineering"),
    ("0200Athenaeus.", "cooking"),
    # Latin Crafts, Pigments, Metals, Engineering & Agronomy
    ("0025BCEVitruvius.DeArchitectura7_Pigments", "crafts_manufacturing"),
    ("0025BCEVitruvius.DeArchitectura2_Materials", "engineering"),
    ("0025BCEVitruvius.DeArchitectura8_Hydraulics", "engineering"),
    ("0025BCEVitruvius.DeArchitectura10_Machines", "engineering"),
    ("0077Pliny.NaturalisHistoria_MineralsMetals", "crafts_manufacturing"),
    ("0625Isidore.Etymologiae16_LapidesMetalla", "crafts_manufacturing"),
    ("0625Isidore.Etymologiae19_CraftsTextiles", "crafts_manufacturing"),
    ("0160BCECato.DeAgriCultura", "agronomy_botany"),
    ("0065Columella.DeReRustica", "agronomy_botany"),
    ("0037BCEVarro.DeReRustica", "agronomy_botany"),
    ("0450Palladius.OpusAgriculturae", "agronomy_botany"),
    ("0625Isidore.Etymologiae17_Botanica", "agronomy_botany"),
    ("0840WalafridStrabo.Hortulus", "agronomy_botany"),
    ("1070MacerFloridus.DeViribusHerbarum", "agronomy_botany"),
)


def list_disciplines() -> list[dict[str, str]]:
    return [dict(d) for d in DISCIPLINES]


def infer_document_discipline(
    doc_id: str,
    title: str = "",
    author: str = "",
    genre: str = "",
    source_type: str = "",
    domain: str = "",
) -> str:
    """Deterministically infer the primary technical discipline / sub-category of a document."""
    did = (doc_id or "").strip()
    for prefix, disc in _EXPLICIT_OVERRIDES:
        if did == prefix or did.startswith(prefix):
            return disc

    if domain == "historical_technical":
        blob_ht = f"{did} {title} {genre}".lower()
        if any(k in blob_ht for k in ("alchem", "vitriol", "acid", "distill", "elixir")):
            return "alchemy_chemistry"
        return "crafts_manufacturing"

    st = (source_type or "").lower()
    if st == "cookbook_dietetics":
        return "cooking"

    blob = f"{did} {title} {author} {genre}".lower()

    # Trade / Hisba / Genizah merchant & legal-trade records
    if any(k in blob for k in ("hisba", "muhtasib", "nihayatrutba", "macalimqurba")):
        return "trade_guilds"

    if st == "genizah_pgp":
        if any(k in blob for k in ("alchem", "elixir", "mercury", "vitriol", "sulfur", "distill")):
            return "alchemy_chemistry"
        if any(k in blob for k in ("silk", "linen", "flax", "indigo", "dye", "textile", "gold", "silver", "glass", "paper", "leather", "soap", "metal", "jewel")):
            return "crafts_manufacturing"
        if any(k in blob for k in ("sugar", "wine", "cheese", "bread", "cook", "food", "honey", "oil", "spice")):
            return "cooking"
        if any(k in blob for k in ("prescrip", "medic", "pharmac", "physician", "doctor", "eye", "remedy", "materia medica")):
            return "medicine"
        if any(k in blob for k in ("trade", "india book", "letter", "legal", "account", "list", "inventory", "merchant", "petition", "state")):
            return "trade_guilds"
        return "medicine"

    if any(k in blob for k in ("ritual", "magic", "pgm", "amulet", "talisman", "incant", "liturg", "divin", "sihr", "ruqya", "tilasm", "grimoir", "mantra", "tantra", "purific", "exorcis")):
        return "ritual_magic_liturgy"
    if any(k in blob for k in ("festival", "ceremon", "procession", "banquet", "ordinance", "municip", "civic", "protocol", "calendar_feast", "marasim", "mawasim", "public_game", "logistics")):
        return "civic_festival_admin"
    if any(k in blob for k in ("charter", "contract", "notar", "deed", "court", "law", "legal", "statute", "decree", "treaty", "tax_roll", "will", "fiqh", "shurut", "kanzlei", "ratsprotokoll", "ratsbuch")):
        return "legal_diplomatic"
    if any(k in blob for k in ("astronom", "astrolog", "zij", "calendar", "ephemer", "astrolab", "almagest", "math", "arithm", "geometr", "computus")):
        return "astronomy_calendar_math"
    if any(k in blob for k in ("alchem", "kimiya", "jaldaki", "jabir", "elixir", "sirrasrar", "chym")):
        return "alchemy_chemistry"
    if any(k in blob for k in ("engineer", "architect", "vitruvius", "pneumat", "automat", "hydraul", "machin", "hiyal", "jazari")):
        return "engineering"
    if any(k in blob for k in ("pigment", "metall", "mineral", "lapid", "jawahir", "jamahir", "kuttab", "ink", "dye", "textil", "glass", "assay", "smelt")):
        return "crafts_manufacturing"
    if any(k in blob for k in ("filaha", "agricult", "rustica", "hortul", "botan", "plantar", "odorib", "herbar", "nabat", "perfum", "anwa")):
        return "agronomy_botany"
    if any(k in blob for k in ("coquinar", "cook", "tabikh", "aghdhiya", "ashriba", "cibaria", "cibor", "aliment", "victu", "halwa", "mawaid", "deipnosoph")):
        return "cooking"
    if any(k in blob for k in ("chronicle", "correspondence", "letter", "diary", "travel", "history", "geograph", "miscellan", "custom")):
        return "general_humanities"

    # Keep backwards compatibility with medical corpora while allowing explicit non-medical sources to stay general
    if any(k in blob for k in ("tibb", "medic", "pharmac", "galen", "dioscor", "hippocrat", "celsus", "ayurved", "caraka", "susrut", "remed", "prescrip", "herbal", "materia", "clinical", "drug", "syrup", "antidot", "qanon", "hawi", "baytar", "razi", "sina")):
        return "medicine"
    if domain in {"arabic_premodern", "greek_ancient", "latin_medieval", "sanskrit_ayurveda"} and st in {"openiti", "first1kgreek", "byzantine_greek", "papyrus_dclp", "perseus_latin", "gretil_sanskrit"}:
        return "medicine"
    return "general_humanities"


def get_discipline_summary(store: Any, domain: str = "arabic_premodern") -> list[dict[str, Any]]:
    """Return document, token, and clean-cluster counts per discipline in a domain."""
    doc_stats = {
        str(r["discipline"] or "medicine"): {
            "documents": int(r["n_docs"]),
            "tokens": int(r["n_tokens"]),
        }
        for r in store.conn.execute(
            """
            SELECT discipline, COUNT(*) AS n_docs, COALESCE(SUM(token_count), 0) AS n_tokens
            FROM documents
            WHERE domain = ?
            GROUP BY discipline
            """,
            (domain,),
        ).fetchall()
    }
    cl_stats = {
        str(r["discipline"] or "medicine"): int(r["n_clusters"])
        for r in store.conn.execute(
            """
            SELECT doc.discipline, COUNT(DISTINCT o.cluster_id) AS n_clusters
            FROM occurrences o
            JOIN documents doc ON doc.doc_id = o.doc_id
            JOIN clusters c ON c.cluster_id = o.cluster_id
            WHERE c.domain = ? AND c.near_known_flag = 0
            GROUP BY doc.discipline
            """,
            (domain,),
        ).fetchall()
    }

    out: list[dict[str, Any]] = []
    for meta in DISCIPLINES:
        did = meta["id"]
        ds = doc_stats.get(did, {"documents": 0, "tokens": 0})
        out.append(
            {
                **meta,
                "documents": ds["documents"],
                "tokens": ds["tokens"],
                "clusters": cl_stats.get(did, 0),
            }
        )
    return out


def get_cross_discipline_bridges(
    store: Any,
    domain: str = "arabic_premodern",
    discipline_a: str | None = None,
    discipline_b: str | None = None,
    limit: int = 80,
) -> dict[str, Any]:
    """Compute Discipline x Discipline co-bridge matrix and rare terms bridging >= 2 disciplines."""
    summary = get_discipline_summary(store, domain=domain)
    active_discs = [d["id"] for d in summary if d["documents"] > 0]

    # Map every clean cluster to its distinct disciplines
    rows = store.conn.execute(
        """
        SELECT
            c.cluster_id, c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences,
            c.attestation_kind, c.dict_status,
            d.english_gloss, d.transliteration, d.category, d.is_mystery,
            GROUP_CONCAT(DISTINCT doc.discipline) AS disciplines_csv,
            COUNT(DISTINCT doc.discipline) AS n_disciplines
        FROM clusters c
        JOIN occurrences o ON o.cluster_id = c.cluster_id
        JOIN documents doc ON doc.doc_id = o.doc_id
        LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
        WHERE c.domain = ? AND c.near_known_flag = 0 AND doc.discipline != ''
        GROUP BY c.cluster_id
        HAVING COUNT(DISTINCT doc.discipline) >= 2
        ORDER BY n_disciplines DESC, c.doc_count DESC, c.total_occurrences DESC
        """,
        (domain,),
    ).fetchall()

    pair_counts: Counter[tuple[str, str]] = Counter()
    all_bridges: list[dict[str, Any]] = []

    da = (discipline_a or "").strip()
    db = (discipline_b or "").strip()

    for r in rows:
        discs = sorted({x.strip() for x in (r["disciplines_csv"] or "").split(",") if x.strip()})
        for x, y in combinations(discs, 2):
            pair_counts[(x, y)] += 1
        if da and da not in discs:
            continue
        if db and db not in discs:
            continue
        item = dict(r)
        item["disciplines"] = discs
        item["romanized"] = item.get("transliteration") or store._romanize_for_domain(
            domain, item["canonical_form"]
        )
        all_bridges.append(item)

    matrix_cells = [
        {"a": a, "b": b, "shared_clusters": cnt}
        for (a, b), cnt in pair_counts.most_common()
    ]

    return {
        "domain": domain,
        "disciplines": summary,
        "active_disciplines": active_discs,
        "total_multi_discipline_clusters": len(rows),
        "filtered_count": len(all_bridges),
        "filter_a": da,
        "filter_b": db,
        "pair_matrix": matrix_cells,
        "bridges": all_bridges[:limit],
    }


CROSS_DISCIPLINE_ANALYSIS_PROMPT = """You are a historian of premodern science, technology, material culture, and philology (covering medicine, cooking, alchemy/chemistry, metallurgy, pigments/inks/dyes, agronomy, engineering, and craft guilds).

You are given passages mentioning the SAME rare historical term or material across MULTIPLE distinct disciplines (e.g., an ingredient or mineral appearing in both a medical pharmacopoeia, a culinary cookbook, an alchemical treatise, or a craft/guild manual).
Analyze how and why this term bridges these disciplines. Never fabricate certainty; note if it looks like a homograph rather than the same substance.

Return ONLY a valid JSON object:
{
  "material_or_concept": "Concise English identification of the bridging substance, tool, or concept",
  "is_true_bridge": true,
  "bridge_type": "shared_raw_material | shared_process_or_tool | dietary_medical_overlap | alchemical_craft_transfer | trade_commodity | homograph_coincidence",
  "cross_discipline_summary": "2-3 sentence synthesis explaining how this term travels between these disciplines and what the cross-category link reveals historically.",
  "role_by_discipline": [
    {"discipline": "discipline name", "role": "1-sentence description of how it is used or prepared in this discipline"}
  ],
  "semantic_shift_notes": "Did its meaning, preparation, purity grade, or dosage change when moving from one craft/field to another?"
}"""


def analyze_cross_discipline_transfer(
    store: Any,
    router: Any,
    cluster_id: int,
    model: str | None = None,
) -> dict[str, Any]:
    """Use Lemonade LLM to explain how a rare term/material transfers across multiple disciplines."""
    detail = store.cluster_detail(cluster_id)
    if not detail:
        raise ValueError(f"Cluster {cluster_id} not found")
    domain = detail["domain"]

    rows = store.conn.execute(
        """
        SELECT o.occ_id, o.doc_id, o.surface_form, o.context_before, o.context_after,
               d.title, d.date_ah, d.region, d.discipline
        FROM occurrences o
        JOIN documents d ON d.doc_id = o.doc_id
        WHERE o.cluster_id = ?
        ORDER BY d.discipline, d.date_ah ASC NULLS LAST, o.occ_id
        LIMIT 80
        """,
        (cluster_id,),
    ).fetchall()

    by_disc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        disc = str(r["discipline"] or "medicine")
        if len(by_disc[disc]) < 2:
            by_disc[disc].append(dict(r))

    if len(by_disc) < 2:
        raise ValueError("This cluster currently appears in only 1 discipline — pick a multi-discipline bridge cluster.")

    blocks: list[str] = []
    for disc, occs in by_disc.items():
        dmeta = DISCIPLINE_MAP.get(disc, {"label": disc})
        blocks.append(f"=== {dmeta['label']} ({disc}) ===")
        for o in occs:
            yr = f"{o['date_ah']} AH" if (domain == "arabic_premodern" and o["date_ah"]) else (f"{o['date_ah']} CE" if o["date_ah"] else "undated")
            blocks.append(
                f"- {o['doc_id']} ({o['title']}, {yr}): {o['context_before']} 【{o['surface_form']}】 {o['context_after']}"
            )

    gloss = (detail.get("dossier") or {}).get("english_gloss") or ""
    user_prompt = (
        f"Domain: {domain}\n"
        f"Term: {detail['romanized']} ({detail['canonical_form']})\n"
        f"Current gloss (if known): {gloss or 'unknown'}\n"
        f"Disciplines bridged: {', '.join(DISCIPLINE_MAP.get(d, {'label': d})['label'] for d in by_disc)}\n\n"
        f"Attested contexts by discipline:\n" + "\n".join(blocks)
    )
    parsed, model_used = router.chat_json(
        system_prompt=CROSS_DISCIPLINE_ANALYSIS_PROMPT,
        user_prompt=user_prompt,
        model=model,
        role="dossier",
        temperature=0.2,
    )
    return {
        "cluster_id": cluster_id,
        "romanized": detail["romanized"],
        "canonical_form": detail["canonical_form"],
        "disciplines": sorted(by_disc.keys()),
        "model_used": model_used,
        "analysis": parsed,
    }
