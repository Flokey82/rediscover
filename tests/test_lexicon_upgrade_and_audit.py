"""Unit tests for upgraded multi-sense dictionaries, parser bug fixes, and lexicon audit."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from rediscover.core.dict_sqlite import compile_vocabs_to_sqlite, resolve_sqlite_dict_path
from rediscover.core.lexicon_audit import generate_lexicon_audit_report, run_tier0_local_recheck
from rediscover.domains.arabic_premodern.dictionaries import (
    OfficialDictionaryIndex,
    _clean_arabic_wikt_token,
    _persian_to_arabic_forms,
    compile_official_dictionary_index,
)
from rediscover.domains.classical_dictionaries import (
    ClassicalDictionaryIndex,
    build_classical_dictionary_index,
)
from rediscover.domains.sanskrit_ayurveda.dictionaries import (
    SanskritDictionaryIndex,
    build_sanskrit_dictionary_index,
)


def test_arabic_wikt_cleaning_and_persian_mapping() -> None:
    # Reject raw wikitext inflection markup and junk
    assert _clean_arabic_wikt_token("# inflection of استحل : ## second-person") == ("", False)
    assert _clean_arabic_wikt_token(" (n)") == ("", False)
    assert _clean_arabic_wikt_token("برباريس") == ("برباريس", False)
    # Collapse 2-word pure Arabic botanical compounds
    assert _clean_arabic_wikt_token("جند بيدستر") == ("جندبيدستر", True)
    # Persian -> Arabic transliteration variants
    p_forms = _persian_to_arabic_forms("شیرخشت")
    assert "شيرخشت" in p_forms
    p_forms2 = _persian_to_arabic_forms("مرداسنگ")
    assert "مرداسنك" in p_forms2 and "مرداسنق" in p_forms2


def test_arabic_surface_recovery_and_morph_fixes(tmp_path: Path) -> None:
    idx_p = tmp_path / "official_dictionaries.json"
    compile_official_dictionary_index(
        classical_terms={"برباريس", "انضغط", "استحجر", "يقولوا", "زراوند", "مطفئ", "جخش"},
        dozy_terms={"كمادريوس", "قلقنت"},
        wiktionary_terms={"جندبيدستر"},
        persian_terms={"شيرخشك"},
        wiktionary_glosses={"برباريس": "barberry", "شيرخشك": "manna resin"},
        multi_senses={"برباريس": [["Arabic Wiktionary", "barberry (Berberis)"]]},
        output_path=idx_p,
    )
    compile_vocabs_to_sqlite(vocabs_dir=tmp_path, target_filename="dictionaries_v2.sqlite")
    assert resolve_sqlite_dict_path(tmp_path) == tmp_path / "dictionaries_v2.sqlite"

    idx = OfficialDictionaryIndex(idx_p)
    # 1. Proclitic-stripped cluster 'رباريس' recovered via raw surface form 'البرباريس'
    r1 = idx.check_cluster("رباريس", "رٮارٮس", {"رباريس": 2}, raw_surface_forms=["البرباريس"])
    assert r1["dict_status"] == "in_classical_dict"
    assert r1["wiktionary_gloss"] == "barberry"
    assert r1.get("dict_senses")

    # 2. Middle Arabic plural missing alif al-wiqaya: يقولو -> يقولوا
    r2 = idx.check_cluster("يقولو", "ٮڡولو")
    assert r2["dict_status"] == "in_classical_dict"

    # 3. Form VII masdar & Form X imperfect (without falsely matching Sogdian place name بانجخاش -> جخش!)
    assert idx.check_cluster("انضغاط", "اٮصعاط")["dict_status"] == "in_classical_dict"
    assert idx.check_cluster("يستحجر", "ٮسٮححر")["dict_status"] == "in_classical_dict"
    assert idx.check_cluster("بانجخاش", "ٮاٮححاس")["dict_status"] == "unattested"

    # 4. Persian loanword tier
    r_fa = idx.check_cluster("شيرخشك", "سٮرحسك")
    assert r_fa["dict_status"] == "in_classical_dict"
    assert "persian_wiktionary" in r_fa["in_dictionaries"]

    # 5. Loanword metathesis & voicing (زرواند -> زراوند, قلقند -> قلقنت)
    assert idx.check_cluster("زرواند", "ررواٮد")["dict_status"] == "in_classical_dict"
    assert idx.check_cluster("قلقند", "ڡلڡٮد")["dict_status"] == "dozy_only"


def test_greek_missing_sigma_and_latin_participle_fixes(tmp_path: Path) -> None:
    gr_p = tmp_path / "official_dict_greek.json"
    build_classical_dictionary_index(
        domain="greek_ancient",
        classical_terms={"εμπροσθεν", "αναμειγνυμι", "ευπνοοσ"},
        wiktionary_terms=set(),
        glosses={"εμπροσθεν": "in front", "αναμειγνυμι": "mix up", "ευπνοοσ": "easy to breathe"},
        multi_senses={"εμπροσθεν": [["LSJ", "in front, before"]]},
        output_path=gr_p,
    )
    la_p = tmp_path / "official_dict_latin.json"
    build_classical_dictionary_index(
        domain="latin_medieval",
        classical_terms={"praetenuis", "extubero", "perungo", "sterilesco", "holusatrum", "eam"},
        wiktionary_terms=set(),
        glosses={"praetenuis": "very thin", "extubero": "swell out", "holusatrum": "alexanders"},
        multi_senses={"praetenuis": [["Whitaker's Words", "very thin; very slender"]]},
        output_path=la_p,
    )
    compile_vocabs_to_sqlite(vocabs_dir=tmp_path, target_filename="dictionaries_v2.sqlite")

    gr_idx = ClassicalDictionaryIndex(gr_p, "greek_ancient")
    r_sig = gr_idx.check_cluster("εμπροθεν", "εμπροθεν")
    assert r_sig["dict_status"] == "ocr_artifact"
    assert r_sig["match_type"] == "missing_sigma_ocr"
    assert r_sig["rasm_dict_match"] == "εμπροσθεν"

    la_idx = ClassicalDictionaryIndex(la_p, "latin_medieval")
    assert la_idx.check_cluster("praetenui", "praetenui")["dict_status"] == "in_classical_dict"
    assert la_idx.check_cluster("extuberans", "extuberans")["dict_status"] == "in_classical_dict"
    assert la_idx.check_cluster("sterilescere", "sterilescere")["dict_status"] == "in_classical_dict"
    assert la_idx.check_cluster("perunguere", "perunguere")["dict_status"] == "in_classical_dict"
    assert la_idx.check_cluster("olusatrum", "olusatrum")["dict_status"] == "in_classical_dict"
    r_ocr = la_idx.check_cluster("earn", "earn")
    assert r_ocr["dict_status"] == "ocr_artifact"


def test_sanskrit_anusvara_and_compound_hints(tmp_path: Path) -> None:
    sk_p = tmp_path / "official_dict_sanskrit.json"
    build_sanskrit_dictionary_index(
        classical_terms={"saṃśoṣa", "samāsa", "kva", "vajra", "mūṣā"},
        glosses={"saṃśoṣa": "drying up", "samāsa": "summary", "vajra": "diamond", "mūṣā": "crucible"},
        multi_senses={"vajra": [["Cologne MW", "diamond, thunderbolt"]]},
        output_path=sk_p,
    )
    compile_vocabs_to_sqlite(vocabs_dir=tmp_path, target_filename="dictionaries_v2.sqlite")

    sk_idx = SanskritDictionaryIndex(sk_p)
    assert sk_idx.check_cluster("samśoṣay", "samsosay")["dict_status"] == "in_classical_dict"
    assert sk_idx.check_cluster("samāsena", "samasena")["dict_status"] == "in_classical_dict"
    assert sk_idx.check_cluster("kvacid", "kbacid")["dict_status"] == "in_classical_dict"
    # Compound remains unattested (not blindly dismissed) WITH non-destructive compound_parts hint!
    r_cmp = sk_idx.check_cluster("vajramūṣā", "bajramusa")
    assert r_cmp["dict_status"] == "unattested"
    parts = r_cmp.get("compound_parts") or []
    assert [p["part"] for p in parts] == ["vajra", "mūṣā"]


def test_tier0_lexicon_audit_and_report(tmp_path: Path) -> None:
    # Build minimal mock rediscover.db + dictionary
    vdir = tmp_path / "vocabs"
    vdir.mkdir()
    build_sanskrit_dictionary_index(
        classical_terms={"samāsa", "vajra", "mūṣā"},
        glosses={"samāsa": "summary", "vajra": "diamond", "mūṣā": "crucible"},
        output_path=vdir / "official_dict_sanskrit.json",
    )
    compile_vocabs_to_sqlite(vocabs_dir=vdir, target_filename="dictionaries_v2.sqlite")

    rdb = tmp_path / "rediscover.db"
    conn = sqlite3.connect(str(rdb))
    conn.executescript(
        """
        CREATE TABLE clusters (
            cluster_id INTEGER PRIMARY KEY, domain TEXT, variant_key TEXT, canonical_form TEXT,
            variant_forms_json TEXT, doc_count INTEGER, total_occurrences INTEGER, dict_status TEXT
        );
        CREATE TABLE dossiers (
            cluster_id INTEGER PRIMARY KEY, english_gloss TEXT, summary TEXT, category TEXT, is_mystery INTEGER
        );
        CREATE TABLE occurrences (cluster_id INTEGER, surface_form TEXT);
        INSERT INTO clusters VALUES (1, 'sanskrit_ayurveda', 'samasena', 'samāsena', '{"samāsena":5}', 6, 36, 'unattested');
        INSERT INTO clusters VALUES (2, 'sanskrit_ayurveda', 'bajramusa', 'vajramūṣā', '{"vajramūṣā":9}', 9, 83, 'unattested');
        INSERT INTO dossiers VALUES (1, 'in summary / collectively', 'Adverbial usage.', 'other', 0);
        INSERT INTO dossiers VALUES (2, 'diamond-hard clay crucible', 'Used in Rasasastra.', 'tool_apparatus', 1);
        """
    )
    conn.commit()
    conn.close()

    audit_db = tmp_path / "lexicon_audit.sqlite"
    res = run_tier0_local_recheck(rdb, audit_db, vocabs_dir=vdir, domains=("sanskrit_ayurveda",))
    assert res["domains"]["sanskrit_ayurveda"]["checked"] == 2
    assert res["domains"]["sanskrit_ayurveda"]["new_dict_status"]["in_classical_dict"] == 1
    assert res["domains"]["sanskrit_ayurveda"]["new_dict_status"]["unattested"] == 1

    rep_md = tmp_path / "report.md"
    rep = generate_lexicon_audit_report(audit_db, output_md_path=rep_md)
    assert Path(rep["report_path"]).exists()
    assert "sanskrit_ayurveda" in rep_md.read_text(encoding="utf-8")


def test_lexicon_audit_api_hooks(tmp_path: Path) -> None:
    from rediscover.core.lexicon_audit import get_audit_summary, open_audit_db
    from rediscover.core.store import RediscoverStore
    from rediscover.ui.server import create_app

    db_path = tmp_path / "rediscover.db"
    st = RediscoverStore(db_path)
    st.conn.execute(
        """
        INSERT INTO clusters (cluster_id, domain, variant_key, canonical_form, variant_forms_json, doc_count, total_occurrences, idf_score, near_known_flag, dict_status, dict_meta_json)
        VALUES (101, 'arabic_premodern', 'ڡلڡٮد', 'قلقند', '{"قلقند":10}', 18, 65, 2.5, 0, 'in_classical_dict', '{"wiktionary_gloss":"vitriol"}')
        """
    )
    st.conn.execute(
        """
        INSERT INTO dossiers (cluster_id, model_used, english_gloss, transliteration, category, summary, etymology_and_variants, confidence, is_mystery)
        VALUES (101, 'Gemma', 'Qalqand — Alum', 'qalqand', 'mineral', 'Mineral salt.', 'Greek.', 'medium', 0)
        """
    )
    st.conn.commit()
    st.close()

    aud_path = tmp_path / "vocabs" / "lexicon_audit.sqlite"
    aud = open_audit_db(aud_path)
    aud.execute(
        """
        INSERT INTO lexicon_audits (cluster_id, domain, canonical_form, variant_key, doc_count, total_occurrences, old_dict_status, new_dict_status, dict_gloss, dossier_gloss, semantic_verdict, audit_tier, audit_reason)
        VALUES (101, 'arabic_premodern', 'قلقند', 'ڡلڡٮد', 18, 65, 'unattested', 'in_classical_dict', 'vitriol', 'Qalqand — Alum', 'known_dossier_error', 'tier2_llm:Qwen3.6', 'Standard is copper sulfate, not alum')
        """
    )
    aud.commit()
    aud.close()

    assert get_audit_summary(aud_path, domain="arabic_premodern")["verdicts"]["known_dossier_error"] == 1

    app = create_app(db_path=db_path, domain="arabic_premodern")
    endpoints = {getattr(r, "path", ""): getattr(r, "endpoint", None) for r in app.routes}
    assert "/api/lexicon/audit/status" in endpoints
    assert "/api/lexicon/audit/run" in endpoints
    assert "/api/lexicon/audit/refresh-errors" in endpoints

    stat = endpoints["/api/lexicon/audit/status"](active_domain="arabic_premodern")
    assert stat["verdicts"]["known_dossier_error"] == 1

    items = endpoints["/api/clusters"](
        active_domain="arabic_premodern",
        limit=50,
        min_docs=2,
        max_docs=None,
        min_variants=1,
        attestation_kind=None,
        exclude_near_known=True,
        q=None,
        category=None,
        mysteries_only=False,
        homographs_only=False,
        analyzed_only=False,
        source_type=None,
        discipline=None,
        dict_status="audit:known_dossier_error",
        audit_verdict=None,
        hide_seen=False,
        stale_only=False,
    )
    assert len(items) == 1
    assert items[0]["cluster_id"] == 101
    assert items[0]["audit_verdict"] == "known_dossier_error"

    det = endpoints["/api/clusters/{cluster_id}"](cluster_id=101)
    assert det["lexicon_audit"]["semantic_verdict"] == "known_dossier_error"
    assert "copper sulfate" in det["lexicon_audit"]["audit_reason"]
    assert det["external_portal_links"]


def test_online_portal_links_slp1_and_mark_external(tmp_path: Path) -> None:
    from rediscover.core.lexicon_audit import (
        build_external_portal_links,
        get_audit_summary,
        get_cluster_audit,
        iast_to_slp1,
        mark_cluster_found_externally,
        open_audit_db,
        unmark_cluster_found_externally,
    )
    from rediscover.core.store import RediscoverStore
    from rediscover.ui.server import create_app

    # 1. IAST -> SLP1 conversion for Cologne Sanskrit Lexicon API (ś -> S, ṣ -> z)
    assert iast_to_slp1("harītakī") == "harItakI"
    assert iast_to_slp1("vajramūṣā") == "vajramUzA"
    assert iast_to_slp1("saṃśoṣa") == "saMSoza"

    # 2. Portal links across all 4 domains (+ Hebrew Genizah Sefaria link)
    ar_links = build_external_portal_links("arabic_premodern", "قلقند")
    assert any("Almaany" in l["name"] for l in ar_links)
    assert any("Wiktionary" in l["name"] for l in ar_links)
    gen_links = build_external_portal_links("arabic_premodern", "אלקלקנד")
    assert any("Sefaria" in l["name"] for l in gen_links)
    gr_links = build_external_portal_links("greek_ancient", "κακόχυμος")
    assert any("Logeion" in l["name"] for l in gr_links)
    la_links = build_external_portal_links("latin_medieval", "olusatrum")
    assert any("Logeion" in l["name"] for l in la_links)
    sk_links = build_external_portal_links("sanskrit_ayurveda", "vajramūṣā")
    assert any("Cologne" in l["name"] and "vajramUzA" in l["url"] for l in sk_links)

    # 3. DB + mark_cluster_found_externally / unmark_cluster_found_externally + LLM provenance
    db_path = tmp_path / "rediscover.db"
    st = RediscoverStore(db_path)
    st.conn.execute(
        """
        INSERT INTO clusters (cluster_id, domain, variant_key, canonical_form, variant_forms_json, doc_count, total_occurrences, idf_score, near_known_flag, dict_status, dict_meta_json)
        VALUES (202, 'greek_ancient', 'κακοχυμος', 'κακοχυμος', '{"κακοχυμος":6}', 4, 12, 3.1, 0, 'unattested', '{}')
        """
    )
    st.conn.execute(
        """
        INSERT INTO dossiers (cluster_id, model_used, english_gloss, transliteration, category, summary, etymology_and_variants, confidence, is_mystery)
        VALUES (202, 'Gemma', 'of bad humors', 'kakochymos', 'disease_symptom', 'Humoral term.', 'Greek.', 'high', 1)
        """
    )
    st.conn.commit()
    st.close()

    aud_path = tmp_path / "vocabs" / "lexicon_audit.sqlite"
    aud = open_audit_db(aud_path)
    aud.execute(
        """
        INSERT INTO lexicon_audits (
            cluster_id, domain, canonical_form, variant_key, doc_count, total_occurrences,
            old_dict_status, new_dict_status, semantic_verdict, audit_tier, audit_reason,
            llm_model_checked, llm_knows_word
        )
        VALUES (202, 'greek_ancient', 'κακοχυμος', 'κακοχυμος', 4, 12, 'unattested', 'unattested',
                'genuinely_unattested', 'tier2_llm:Qwen3.6-27B-MTP-GGUF', 'Not recognized',
                'Qwen3.6-27B-MTP-GGUF', 0)
        """
    )
    aud.commit()
    aud.close()

    # Check provenance before marking external
    rec0 = get_cluster_audit(aud_path, 202)
    assert rec0 is not None
    assert rec0["llm_model_checked"] == "Qwen3.6-27B-MTP-GGUF"
    assert rec0["llm_knows_word"] is False

    # Mark found externally (novel_sense)
    mres = mark_cluster_found_externally(
        audit_db_path=aud_path,
        rediscover_db_path=db_path,
        cluster_id=202,
        source_name="Logeion (LSJ)",
        url="https://logeion.uchicago.edu/κακόχυμος",
        note="Attested in Galen for bad juices",
        meaning_relation="novel_sense",
    )
    assert mres["semantic_verdict"] == "known_novel_sense"
    assert mres["external_found_source"] == "Logeion (LSJ)"
    assert mres["dict_status"] == "found_externally"
    # Verify summary counts found_externally
    summ = get_audit_summary(aud_path, domain="greek_ancient")
    assert summ["found_externally"] == 1

    # Verify rediscover.db synced cleanly
    c_chk = sqlite3.connect(str(db_path))
    row = c_chk.execute("SELECT dict_status, dict_meta_json FROM clusters WHERE cluster_id = 202").fetchone()
    c_chk.close()
    assert row[0] == "found_externally"
    meta = json.loads(row[1])
    assert meta["external_found"]["source"] == "Logeion (LSJ)"
    assert meta["external_found"]["url"] == "https://logeion.uchicago.edu/κακόχυμος"

    # Verify FastAPI route endpoints directly (no TestClient inside Windows sandbox)
    app = create_app(db_path=db_path, domain="greek_ancient")
    route_map = {
        (getattr(r, "path", ""), tuple(sorted(getattr(r, "methods", set()) or set()))): getattr(r, "endpoint", None)
        for r in app.routes
    }
    assert any(p == "/api/lexicon/online/batch" for p, _ in route_map)
    assert any(p == "/api/clusters/{cluster_id}/online-lookup" for p, _ in route_map)
    post_mark = next(fn for (p, m), fn in route_map.items() if p == "/api/clusters/{cluster_id}/mark-external" and "POST" in m)
    del_mark = next(fn for (p, m), fn in route_map.items() if p == "/api/clusters/{cluster_id}/mark-external" and "DELETE" in m)
    get_detail = next(fn for (p, m), fn in route_map.items() if p == "/api/clusters/{cluster_id}" and "GET" in m)
    get_clusters = next(fn for (p, m), fn in route_map.items() if p == "/api/clusters" and "GET" in m)

    # Mark via POST endpoint with same_meaning
    res_post = post_mark(
        cluster_id=202,
        payload={
            "source_name": "Greek Wiktionary",
            "url": "https://el.wiktionary.org/wiki/κακόχυμος",
            "note": "Exact match",
            "meaning_relation": "same_meaning",
        },
    )
    assert res_post["semantic_verdict"] == "found_externally"

    # Detail includes external_portal_links + external_found_source + llm provenance
    det = get_detail(cluster_id=202)
    assert det["dict_status"] == "found_externally"
    assert det["lexicon_audit"]["external_found_source"] == "Greek Wiktionary"
    assert det["lexicon_audit"]["llm_model_checked"] == "Qwen3.6-27B-MTP-GGUF"
    assert det["lexicon_audit"]["llm_knows_word"] is False
    assert any("Logeion" in l["name"] for l in det["external_portal_links"])

    # Sidebar filter dict_status="found_externally" returns cluster 202 with provenance fields
    rows = get_clusters(
        active_domain="greek_ancient",
        limit=50,
        min_docs=2,
        max_docs=None,
        min_variants=1,
        attestation_kind=None,
        exclude_near_known=True,
        q=None,
        category=None,
        mysteries_only=False,
        homographs_only=False,
        analyzed_only=False,
        source_type=None,
        discipline=None,
        dict_status="found_externally",
        audit_verdict=None,
        hide_seen=False,
        stale_only=False,
    )
    assert len(rows) == 1
    assert rows[0]["cluster_id"] == 202
    assert rows[0]["external_found_source"] == "Greek Wiktionary"
    assert rows[0]["llm_model_checked"] == "Qwen3.6-27B-MTP-GGUF"
    assert rows[0]["llm_knows_word"] is False

    # Unmark via DELETE endpoint restores previous dict_status ('unattested')
    res_del = del_mark(cluster_id=202)
    assert res_del["restored_status"] == "unattested"
    det2 = get_detail(cluster_id=202)
    assert det2["dict_status"] == "unattested"
    assert not det2["lexicon_audit"]["external_found_source"]
