"""Spatiotemporal Trade-Route & Regional Drift analysis (Century x Region corridor matrix)."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from rediscover.core.store import RediscoverStore

# Ordered West -> East across the medieval Islamicate & Mediterranean/Indian Ocean trade corridor
REGIONS_ORDERED: tuple[str, ...] = (
    "al-Andalus",
    "Maghrib & Sicily",
    "Egypt & Genizah",
    "Levant / Syria",
    "Iraq",
    "Yemen & Red Sea",
    "Persia & Central Asia",
)

REGION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("al-Andalus", re.compile(r"(?:andalus|qurtuba|cordoba|seville|ishbil|malaga|maliqi|granada|toledo|ibnzuhr|ibncawwam|ibnbassal|ibnrushd|ibnbaytar|ibnhabib|ibnbashkuwal|ibnjuljul|saqati)", re.I)),
    ("Maghrib & Sicily", re.compile(r"(?:maghrib|ifriq|qayrawan|kairouan|tunis|fez|siqil|sicil|palermo|israili|ibnjazzar|tripoli)", re.I)),
    ("Egypt & Genizah", re.compile(r"(?:misr|fustat|qahira|cairo|alexand|iskandar|genizah|pgp|damiri|jaldaki|ibnridwan|ibnmaymun|maimonid|ibnnafis|antaki)", re.I)),
    ("Levant / Syria", re.compile(r"(?:sham|dimashq|damasc|halab|aleppo|quds|jerusalem|tyre|sur|karaki|ibnquff|dhahabi|ibnqayyim|ibntulun|ibnwardi|ibnmutran|hubaysh|yahyaibnbitriq)", re.I)),
    ("Iraq", re.compile(r"(?:iraq|baghdad|basra|kufa|mosul|mawsil|hilla|kindi|hunayn|ishaqibnhunayn|jahiz|ibnqutayba|ibnhubal|ibnbutlan|ibnbakhtishuc|masawayh|ibnhanbal|bandaniji|karkhi|ibnsabur)", re.I)),
    ("Yemen & Red Sea", re.compile(r"(?:yemen|yaman|aden|zabid|sana|rasul|turkumani\.muctamid|ashrafibnyusuf|hijaz|makka|madina)", re.I)),
    ("Persia & Central Asia", re.compile(r"(?:persia|fars|jibal|daylam|khurasan|mawaran|rayy|shiraz|isbahan|isfahan|nisabur|naysabur|ghazna|samarqand|bukhara|tabari|razi|ibnsina|biruni|kilani|jurjani|sijistani)", re.I)),
)


def canonicalize_region(raw_region: str, doc_id: str = "", source_type: str = "") -> str:
    """Map raw OpenITI/Genizah region strings & author/origin cues to canonical trade-corridor buckets."""
    # Check explicit region first
    if raw_region:
        for bucket, pat in REGION_PATTERNS:
            if pat.search(raw_region):
                return bucket
    # Infer from doc_id or source_type when OpenITI tags lacked a born@/resided@ region
    combined = f"{doc_id} {source_type}"
    for bucket, pat in REGION_PATTERNS:
        if pat.search(combined):
            return bucket
    if source_type == "genizah_pgp":
        return "Egypt & Genizah"
    return "Other / Unspecified"


def date_to_century_bucket(date_ah: int | None) -> tuple[int, str]:
    """Bucket a Hijri death/composition date into a clean Century AH (+ approx CE) label."""
    if not date_ah or date_ah <= 0:
        return (99, "Undated")
    cent = ((date_ah - 1) // 100) + 1
    if cent <= 3:
        return (3, "2nd–3rd AH (8th–9th c. CE)")
    if cent >= 10:
        return (10, "10th–11th AH (16th–17th c. CE)")
    ce_start = int(round(622 + (cent - 1) * 100 * 0.9702))
    ce_end = ce_start + 97
    return (cent, f"{cent}th AH ({ce_start}–{ce_end} CE)")


def compute_spatiotemporal_map(
    store: RediscoverStore,
    domain: str = "arabic_premodern",
    cluster_id: int | None = None,
) -> dict[str, Any]:
    """Build Century x Region heatmap + migration path (corpus-wide or for a single substance)."""
    conn = store.conn

    # 1. Load documents in domain
    doc_rows = conn.execute(
        """
        SELECT doc_id, title, author, date_ah, region, source_type, token_count
        FROM documents
        WHERE domain = ?
        """,
        (domain,),
    ).fetchall()
    doc_meta: dict[str, dict[str, Any]] = {}
    for r in doc_rows:
        reg = canonicalize_region(r["region"] or "", r["doc_id"], r["source_type"] or "")
        cent_ord, cent_label = date_to_century_bucket(r["date_ah"])
        doc_meta[r["doc_id"]] = {
            "doc_id": r["doc_id"],
            "title": r["title"],
            "date_ah": r["date_ah"],
            "region": reg,
            "century_ord": cent_ord,
            "century_label": cent_label,
            "source_type": r["source_type"] or "openiti",
        }

    # 2. Build Century x Region cells
    cell_docs: dict[tuple[int, str], set[str]] = defaultdict(set)
    cell_occs: dict[tuple[int, str], int] = Counter()
    century_labels: dict[int, str] = {}
    cluster_info: dict[str, Any] | None = None
    migration_stops: list[dict[str, Any]] = []

    if cluster_id is not None:
        detail = store.cluster_detail(cluster_id)
        if not detail:
            raise ValueError(f"Cluster {cluster_id} not found")
        cluster_info = {
            "cluster_id": cluster_id,
            "canonical_form": detail["canonical_form"],
            "romanized": detail["romanized"],
            "variant_key": detail["variant_key"],
            "english_gloss": (detail.get("dossier") or {}).get("english_gloss", ""),
            "doc_count": detail["doc_count"],
        }
        occ_rows = conn.execute(
            """
            SELECT doc_id, surface_form, COUNT(*) AS n
            FROM occurrences
            WHERE cluster_id = ?
            GROUP BY doc_id
            """,
            (cluster_id,),
        ).fetchall()
        for r in occ_rows:
            dm = doc_meta.get(r["doc_id"])
            if not dm:
                continue
            key = (dm["century_ord"], dm["region"])
            century_labels[dm["century_ord"]] = dm["century_label"]
            cell_docs[key].add(r["doc_id"])
            cell_occs[key] += int(r["n"])
            migration_stops.append(
                {
                    "date_ah": dm["date_ah"],
                    "century_ord": dm["century_ord"],
                    "century_label": dm["century_label"],
                    "region": dm["region"],
                    "doc_id": r["doc_id"],
                    "source_type": dm["source_type"],
                    "surface_form": r["surface_form"],
                    "occurrences": int(r["n"]),
                }
            )
        migration_stops.sort(key=lambda s: (s["date_ah"] or 9999, s["region"], s["doc_id"]))
    else:
        for did, dm in doc_meta.items():
            key = (dm["century_ord"], dm["region"])
            century_labels[dm["century_ord"]] = dm["century_label"]
            cell_docs[key].add(did)
            cell_occs[key] += 1

    centuries_sorted = [
        {"ord": k, "label": century_labels[k]}
        for k in sorted(century_labels.keys())
        if k != 99
    ]
    if 99 in century_labels:
        centuries_sorted.append({"ord": 99, "label": "Undated"})

    active_regions = list(REGIONS_ORDERED)
    if any(reg == "Other / Unspecified" for _, reg in cell_docs.keys()):
        active_regions.append("Other / Unspecified")

    cells: list[dict[str, Any]] = []
    max_cell_docs = 1
    for c_obj in centuries_sorted:
        cord = c_obj["ord"]
        for reg in active_regions:
            docs_here = sorted(cell_docs.get((cord, reg), set()))
            if docs_here:
                max_cell_docs = max(max_cell_docs, len(docs_here))
            cells.append(
                {
                    "century_ord": cord,
                    "century_label": c_obj["label"],
                    "region": reg,
                    "doc_count": len(docs_here),
                    "occ_count": int(cell_occs.get((cord, reg), 0)),
                    "sample_docs": docs_here[:8],
                }
            )

    # 3. Compute regional-exclusive vs wide trade-route traveler clusters (for corpus overview)
    travelers: list[dict[str, Any]] = []
    exclusives: list[dict[str, Any]] = []
    if cluster_id is None:
        cl_docs: dict[int, set[str]] = defaultdict(set)
        for r in conn.execute(
            """
            SELECT DISTINCT o.cluster_id, o.doc_id
            FROM occurrences o
            JOIN clusters c ON c.cluster_id = o.cluster_id
            WHERE c.domain = ? AND c.near_known_flag = 0
            """,
            (domain,),
        ).fetchall():
            dm = doc_meta.get(r["doc_id"])
            if dm and dm["region"] != "Other / Unspecified":
                cl_docs[int(r["cluster_id"])].add(dm["region"])

        meta_rows = conn.execute(
            """
            SELECT c.cluster_id, c.canonical_form, c.variant_key, c.doc_count, c.total_occurrences,
                   d.english_gloss, d.transliteration, d.category
            FROM clusters c
            LEFT JOIN dossiers d ON d.cluster_id = c.cluster_id
            WHERE c.domain = ? AND c.near_known_flag = 0
            """,
            (domain,),
        ).fetchall()
        for r in meta_rows:
            cid = int(r["cluster_id"])
            regs = sorted(cl_docs.get(cid, set()))
            if not regs:
                continue
            rom = r["transliteration"] or store._romanize_for_domain(domain, r["canonical_form"])
            entry = {
                "cluster_id": cid,
                "canonical_form": r["canonical_form"],
                "romanized": rom,
                "variant_key": r["variant_key"],
                "doc_count": int(r["doc_count"]),
                "total_occurrences": int(r["total_occurrences"]),
                "english_gloss": r["english_gloss"] or "",
                "category": r["category"] or "",
                "regions": regs,
                "region_count": len(regs),
            }
            if len(regs) >= 4:
                travelers.append(entry)
            elif len(regs) == 1 and int(r["doc_count"]) >= 3:
                exclusives.append(entry)

        travelers.sort(key=lambda x: (-x["region_count"], -x["doc_count"]))
        exclusives.sort(key=lambda x: (-x["doc_count"], -x["total_occurrences"]))

    return {
        "domain": domain,
        "cluster": cluster_info,
        "regions": active_regions,
        "centuries": centuries_sorted,
        "max_cell_docs": max_cell_docs,
        "cells": cells,
        "migration_stops": migration_stops,
        "trade_route_travelers": travelers[:25],
        "regional_exclusives": exclusives[:25],
    }
