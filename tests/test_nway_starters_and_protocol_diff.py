"""Tests for N-way Cross-Lingual Engine (Sanskrit + custom_*), Non-Medical Starter Packs,
and Universal Protocol Facets + Side-by-Side Evolution Diff.
"""

from __future__ import annotations

from pathlib import Path

from rediscover.core.cross_lingual import (
    compute_cross_lingual_bridges,
    find_cross_lingual_for_cluster,
    universal_consonant_skeleton,
)
from rediscover.core.procedures import (
    build_procedure_index,
    compute_protocol_pair_diff,
    extract_protocol_facets,
)
from rediscover.core.store import RediscoverStore
from rediscover.domains.custom_collection.starter_packs import (
    STARTER_PACK_CATALOG,
    import_starter_packs,
)


def test_universal_skeleton_sanskrit_and_custom_auto_detect() -> None:
    # Sanskrit IAST maps cleanly onto the shared Eurasian consonant skeleton
    assert universal_consonant_skeleton("kuṣṭha", domain="sanskrit_ayurveda") == "KST"
    assert universal_consonant_skeleton("κόστος", domain="greek_ancient") == "KST"
    assert universal_consonant_skeleton("قسط", domain="arabic_premodern") == "KST"
    assert universal_consonant_skeleton("costus", domain="latin_medieval") == "KST"

    # Auto-detect script on custom_* domains
    assert universal_consonant_skeleton("قسط", domain="custom_notes") == "KST"
    assert universal_consonant_skeleton("κόστος", domain="custom_notes") == "KST"
    assert universal_consonant_skeleton("kuṣṭha", domain="custom_notes") == "KST"
    assert universal_consonant_skeleton("cinnabaris", domain="custom_alchemy_crafts") == "KNPRS"


def test_starter_packs_ingest_and_build_protocol_families(tmp_path: Path) -> None:
    db_path = tmp_path / "test_starters.db"
    store = RediscoverStore(db_path)
    try:
        assert set(STARTER_PACK_CATALOG) == {
            "custom_assyrian_rituals",
            "custom_civic_festivals",
            "custom_alchemy_crafts",
        }
        results = import_starter_packs(
            store=store,
            pack_ids=["custom_civic_festivals", "custom_alchemy_crafts", "custom_assyrian_rituals"],
            base_dir=tmp_path / "starters",
            oracc_dir=tmp_path / "no_oracc",  # exercise clean offline fallback for SAA 10 too
            rebuild=True,
            data_root=tmp_path,
        )
        assert len(results) == 3
        by_dom = {r["domain"]: r for r in results}
        assert by_dom["custom_civic_festivals"]["pipeline"]["documents"] == 6
        assert by_dom["custom_alchemy_crafts"]["pipeline"]["documents"] == 6
        assert by_dom["custom_assyrian_rituals"]["pipeline"]["documents"] == 2

        # Verify multi-witness Protocol Variant Families + Facets + Side-by-Side Diff!
        alch_idx = build_procedure_index(store, domain="custom_alchemy_crafts", force=True)
        assert len(alch_idx["procedures"]) >= 8
        assert len(alch_idx["families"]) >= 2
        fam = alch_idx["families"][0]
        assert len(fam["variants"]) >= 2
        v0, v1 = fam["variants"][0], fam["variants"][-1]
        diff = compute_protocol_pair_diff(v0, v1)
        assert diff["witness_a"]["proc_id"] == v0["proc_id"]
        assert diff["witness_b"]["proc_id"] == v1["proc_id"]
        assert len(diff["shared_materials"]) >= 1
        assert len(diff["step_alignment"]) >= 1
        assert diff["year_delta"] is not None

        fest_idx = build_procedure_index(store, domain="custom_civic_festivals", force=True)
        assert len(fest_idx["procedures"]) >= 6
        assert len(fest_idx["families"]) >= 1
        # Facets should capture civic actors, calendar timing, and temple/civic venues
        all_actors = {a for p in fest_idx["procedures"] for a in (p.get("facets") or {}).get("actors", [])}
        all_venues = {v for p in fest_idx["procedures"] for v in (p.get("facets") or {}).get("venues", [])}
        assert all_actors
        assert all_venues
    finally:
        store.close()


def test_extract_protocol_facets_multidiscipline() -> None:
    sample = (
        "On the eve of Corpus Christi at dawn, the Mayor, heralds, and priest assemble at the Guildhall "
        "and proclaim the King's peace before lighting torches at the altar."
    )
    facets = extract_protocol_facets(sample)
    assert any("Herald" in a for a in facets["actors"])
    assert any("Magistrate" in a for a in facets["actors"])
    assert any("Dawn" in t or "Night" in t or "Calendar" in t for t in facets["timing"])
    assert any("Agora" in v or "Sanctuary" in v for v in facets["venues"])
    assert any("Proclamation" in f for f in facets["formulas"])


def test_nway_cross_lingual_includes_sanskrit_and_custom(tmp_path: Path) -> None:
    """Minimal synthetic 4-domain DB verifying 4-way Greek+Arabic+Latin+Sanskrit + custom_ bridging."""
    db_path = tmp_path / "test_nway.db"
    store = RediscoverStore(db_path)
    try:
        # Insert 1 doc + 1 cluster per domain for 'costus' (kuṣṭha / κόστος / قسط / costus) + custom cinnabaris
        docs = [
            ("gr_diosc", "greek_ancient", "Dioscorides", "Dioscorides", None, 65, "first1kgreek"),
            ("ar_razi", "arabic_premodern", "al-Hawi", "al-Razi", 313, 925, "openiti"),
            ("la_pliny", "latin_medieval", "Pliny NH", "Pliny", None, 77, "latin_classical"),
            ("sa_caraka", "sanskrit_ayurveda", "Caraka Samhita", "Caraka", None, 100, "dcs_ayurveda"),
            ("cu_alch", "custom_alchemy_crafts", "Mappae Clavicula", "Anon", None, 850, "starter_pack"),
        ]
        for did, dom, title, auth, dah, dce, st in docs:
            store.conn.execute(
                "INSERT INTO documents (doc_id, uri, title, author, date_ah, date_ce, region, genre, domain, source_type, token_count) "
                "VALUES (?, ?, ?, ?, ?, ?, '', '', ?, ?, 100)",
                (did, did, title, auth, dah, dce, dom, st),
            )
            store.conn.execute(
                "INSERT INTO passages (doc_id, seq_idx, heading, page_ref, raw_text) VALUES (?, 0, '', '', 'test passage')",
                (did,),
            )
        pid_by_doc = {
            r["doc_id"]: int(r["passage_id"])
            for r in store.conn.execute("SELECT doc_id, passage_id FROM passages").fetchall()
        }

        clusters = [
            ("greek_ancient", "kostos", "κόστος", "gr_diosc", "costus root"),
            ("arabic_premodern", "قسط", "قسط", "ar_razi", "costus root"),
            ("latin_medieval", "costus", "costus", "la_pliny", "costus root"),
            ("sanskrit_ayurveda", "kustha", "kuṣṭha", "sa_caraka", "costus root"),
            ("latin_medieval", "cinnabaris", "cinnabaris", "la_pliny", "vermilion cinnabar"),
            ("custom_alchemy_crafts", "cinabaris", "cinnabaris", "cu_alch", "vermilion cinnabar"),
        ]
        cids: dict[tuple[str, str], int] = {}
        for dom, vkey, cform, did, gloss in clusters:
            cur = store.conn.execute(
                "INSERT INTO clusters (domain, variant_key, canonical_form, variant_forms_json, doc_count, total_occurrences, idf_score, near_known_flag) "
                "VALUES (?, ?, ?, '[]', 3, 5, 3.0, 0)",
                (dom, vkey, cform),
            )
            cid = int(cur.lastrowid)
            cids[(dom, cform)] = cid
            store.conn.execute(
                "INSERT INTO occurrences (cluster_id, doc_id, passage_id, surface_form, normalized_form, char_start, char_end, context_before, context_after) "
                "VALUES (?, ?, ?, ?, ?, 0, 4, '', '')",
                (cid, did, pid_by_doc[did], cform, cform),
            )
            store.conn.execute(
                "INSERT INTO dossiers (cluster_id, model_used, category, english_gloss, transliteration, summary, raw_json) "
                "VALUES (?, 'test', 'plant', ?, ?, '', '{}')",
                (cid, gloss, cform),
            )
        store.conn.commit()

        res = compute_cross_lingual_bridges(store)
        assert res["sanskrit_clusters_scanned"] == 1
        assert "custom_alchemy_crafts" in res["custom_domains_scanned"]
        assert res["quadrilingual_bridge_count"] >= 1
        assert any(b.get("is_quadrilingual") and b.get("sanskrit", {}).get("canonical_form") == "kuṣṭha" for b in res["cognate_bridges"])
        assert any(b["bridge_kind"] == "custom_collection_bridge" for b in res["nway_bridges"])

        # Reverse cluster trace from Sanskrit should find Greek, Arabic, and Latin!
        trace = find_cross_lingual_for_cluster(store, cids[("sanskrit_ayurveda", "kuṣṭha")])
        matched_doms = {m["domain"] for m in trace["matches"]}
        assert {"greek_ancient", "arabic_premodern", "latin_medieval"}.issubset(matched_doms)
    finally:
        store.close()
