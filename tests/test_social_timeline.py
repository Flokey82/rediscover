"""Tests for Social Signed Graph & Letter Inbox timeline histogram and period filtering."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rediscover.social.extractor import build_signed_social_graph
from rediscover.social.router import create_social_app
from rediscover.social.store import SocialStore


def _seed_social_store(db_path: Path) -> SocialStore:
    store = SocialStore(db_path)
    letters = [
        {
            "letter_id": "assyria:1",
            "archive": "assyrian_spy_reports_saa05",
            "language": "akkadian",
            "title": "Border report from Urartu",
            "sender_raw": "Ashur-risua",
            "recipient_raw": "Sargon II",
            "date_ce": -715,
            "date_display": "715 BCE",
            "english_text": "The Urartian king suffered a defeat near the pass.",
        },
        {
            "letter_id": "genizah:1",
            "archive": "cairo_genizah_letters",
            "language": "judaeo-arabic",
            "title": "Nahray shipment from Alexandria",
            "sender_raw": "Nahray b. Nissim",
            "recipient_raw": "Barhun b. Ishaq",
            "date_ce": 1045,
            "date_display": "1045 CE",
            "english_text": "I shipped thirty bales of flax to Fustat via Abu Sa'd.",
        },
        {
            "letter_id": "genizah:2",
            "archive": "cairo_genizah_letters",
            "language": "judaeo-arabic",
            "title": "Dispute over silk prices",
            "sender_raw": "Barhun b. Ishaq",
            "recipient_raw": "Nahray b. Nissim",
            "date_ce": 1060,
            "date_display": "1060 CE",
            "english_text": "Abu Sa'd delayed payment and caused losses.",
        },
        {
            "letter_id": "genizah:3",
            "archive": "cairo_genizah_letters",
            "language": "judaeo-arabic",
            "title": "Later merchant ledger",
            "sender_raw": "Halfon b. Nethanel",
            "recipient_raw": "Maimonides",
            "date_ce": 1140,
            "date_display": "1140 CE",
            "english_text": "Pending extraction letter from the 12th century.",
        },
        {
            "letter_id": "genizah:undated",
            "archive": "cairo_genizah_letters",
            "language": "judaeo-arabic",
            "title": "Undated family note",
            "sender_raw": "Musa",
            "recipient_raw": "Yusuf",
            "date_ce": None,
            "date_display": "undated",
            "english_text": "Please send news of our household in Fustat.",
        },
    ]
    for rec in letters:
        store.upsert_letter(rec)

    # Mark first 3 letters as extracted with actors, interactions & opinions
    a_ashur = store.upsert_actor(archive="assyrian_spy_reports_saa05", name="Ashur-risua", date_ce=-715)
    a_sargon = store.upsert_actor(archive="assyrian_spy_reports_saa05", name="Sargon II", date_ce=-715)
    a_nahray = store.upsert_actor(archive="cairo_genizah_letters", name="Nahray b. Nissim", date_ce=1045)
    a_barhun = store.upsert_actor(archive="cairo_genizah_letters", name="Barhun b. Ishaq", date_ce=1045)
    a_abusad = store.upsert_actor(archive="cairo_genizah_letters", name="Abu Sa'd", date_ce=1060)

    with store._lock, store.conn:
        store.conn.execute("UPDATE letters SET extracted = 1 WHERE letter_id IN ('assyria:1', 'genizah:1', 'genizah:2')")
        mentions = [
            ("assyria:1", a_ashur, "Ashur-risua", "sender"),
            ("assyria:1", a_sargon, "Sargon II", "recipient"),
            ("genizah:1", a_nahray, "Nahray", "sender"),
            ("genizah:1", a_barhun, "Barhun", "recipient"),
            ("genizah:2", a_barhun, "Barhun", "sender"),
            ("genizah:2", a_nahray, "Nahray", "recipient"),
            ("genizah:2", a_abusad, "Abu Sa'd", "subject"),
        ]
        for lid, aid, surf, role in mentions:
            store.conn.execute(
                "INSERT INTO actor_mentions (letter_id, actor_id, surface_name, role_in_letter) VALUES (?, ?, ?, ?)",
                (lid, aid, surf, role),
            )
        store.conn.execute(
            """
            INSERT INTO interactions (letter_id, archive, src_actor_id, dst_actor_id, kind, sign, polarity, topic, summary, date_ce)
            VALUES
              ('assyria:1', 'assyrian_spy_reports_saa05', ?, ?, 'reports_to', 'positive', 0.6, 'military', 'Spy report', -715),
              ('genizah:1', 'cairo_genizah_letters', ?, ?, 'sends_goods', 'positive', 0.7, 'trade', 'Shipped flax', 1045)
            """,
            (a_ashur, a_sargon, a_nahray, a_barhun),
        )
        store.conn.execute(
            """
            INSERT INTO opinions (letter_id, archive, speaker_actor_id, audience_actor_id, target_actor_id, polarity, stance, topic, claim, is_gossip, date_ce)
            VALUES ('genizah:2', 'cairo_genizah_letters', ?, ?, ?, -0.8, 'complaint', 'debt', 'Delayed payment', 1, 1060)
            """,
            (a_barhun, a_nahray, a_abusad),
        )
    store.refresh_actor_metrics()
    return store


def test_timeline_histogram_and_period_filters(tmp_path: Path) -> None:
    db_path = tmp_path / "social.db"
    store = _seed_social_store(db_path)
    try:
        # Full histogram across all archives (BCE + CE + undated)
        hist_all = store.get_timeline_histogram(archive=None, bins=60)
        assert hist_all["min_ce"] == -715
        assert hist_all["max_ce"] == 1140
        assert hist_all["dated_count"] == 4
        assert hist_all["undated_count"] == 1
        assert hist_all["extracted_dated_count"] == 3
        assert sum(b["total"] for b in hist_all["bins"]) == 4
        assert sum(b["extracted"] for b in hist_all["bins"]) == 3

        # Single-year archive collapses cleanly to 1 bin with zero division errors
        hist_assyria = store.get_timeline_histogram(archive="assyrian_spy_reports_saa05")
        assert hist_assyria["min_ce"] == -715
        assert hist_assyria["max_ce"] == -715
        assert len(hist_assyria["bins"]) == 1
        assert hist_assyria["bins"][0]["total"] == 1
        assert hist_assyria["bins"][0]["extracted"] == 1

        # list_letters date filtering: strict range vs include_undated vs reversed bounds
        r_11c = store.list_letters(archive="cairo_genizah_letters", date_from=1000, date_to=1100)
        assert r_11c["total"] == 2
        assert {x["letter_id"] for x in r_11c["items"]} == {"genizah:1", "genizah:2"}

        r_11c_undated = store.list_letters(
            archive="cairo_genizah_letters", date_from=1000, date_to=1100, include_undated=True
        )
        assert r_11c_undated["total"] == 3
        assert "genizah:undated" in {x["letter_id"] for x in r_11c_undated["items"]}

        # Reversed bounds auto-normalize cleanly
        r_rev = store.list_letters(date_from=1100, date_to=1000)
        assert r_rev["total"] == 2

        # Signed graph filtered to BCE isolates Assyria only
        g_bce = build_signed_social_graph(store, date_from=-800, date_to=-600)
        assert g_bce["period_letters"] == 1
        assert g_bce["period_extracted_letters"] == 1
        assert {n["label"] for n in g_bce["nodes"]} == {"Ashur-risua", "Sargon II"}
        assert len(g_bce["edges"]) == 1

        # Signed graph filtered to 1055-1070 isolates the 1060 gossip edge only
        g_1060 = build_signed_social_graph(store, archive="cairo_genizah_letters", date_from=1055, date_to=1070)
        assert g_1060["period_letters"] == 1
        assert g_1060["period_extracted_letters"] == 1
        assert len(g_1060["edges"]) == 1
        assert g_1060["edges"][0]["channel"] == "gossip"
        assert g_1060["edges"][0]["samples"][0]["date_ce"] == 1060

        # Signed graph filtered to unextracted 12th c. reports period_letters=1, extracted=0
        g_1140 = build_signed_social_graph(store, archive="cairo_genizah_letters", date_from=1120, date_to=1160)
        assert g_1140["nodes"] == []
        assert g_1140["edges"] == []
        assert g_1140["period_letters"] == 1
        assert g_1140["period_extracted_letters"] == 0
    finally:
        store.close()


def test_social_timeline_api_routes(tmp_path: Path) -> None:
    db_path = tmp_path / "social_api.db"
    seed = _seed_social_store(db_path)
    seed.close()

    app = create_social_app(social_db_path=db_path, data_root=tmp_path)
    with TestClient(app) as client:
        r_tl = client.get("/api/social/timeline", params={"archive": "cairo_genizah_letters"})
        assert r_tl.status_code == 200
        tl = r_tl.json()
        assert tl["min_ce"] == 1045
        assert tl["max_ce"] == 1140
        assert tl["dated_count"] == 3
        assert tl["undated_count"] == 1

        # Zoomed timeline re-bins at high resolution (1-year bars) for a narrow window
        r_zoom = client.get(
            "/api/social/timeline",
            params={"archive": "cairo_genizah_letters", "date_from": 1040, "date_to": 1065, "bins": 56},
        )
        assert r_zoom.status_code == 200
        tz = r_zoom.json()
        assert tz["bin_width"] == 1
        assert tz["axis_min"] == 1040
        assert tz["axis_max"] == 1065
        assert tz["dated_count"] == 2
        assert tz["extracted_dated_count"] == 2
        assert sum(b["total"] for b in tz["bins"]) == 2

        r_let = client.get("/api/social/letters", params={"date_from": 1000, "date_to": 1050})
        assert r_let.status_code == 200
        assert r_let.json()["total"] == 1
        assert r_let.json()["items"][0]["letter_id"] == "genizah:1"

        r_graph = client.get("/api/social/graph", params={"date_from": 1040, "date_to": 1050})
        assert r_graph.status_code == 200
        g = r_graph.json()
        assert len(g["edges"]) == 1
        assert g["edges"][0]["sign"] == "positive"
        assert g["period_letters"] == 1
